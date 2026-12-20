//! Route 2: a group's stacked opening at data layout, its claimed / weight side. Natively
//! `stacked_eval::verify` (`whir_stacked::emit_stacked_verify_chains`) batches every column of a
//! group's stack by `γ^c` (`c` the column's index in the group's order) and, at a chain's final
//! point `at`, weighs polynomial `q` by `Σ_{c in q} γ^c · eq(corner_c, at_high) · eq(point_c,
//! at_low)`, with every column of a table claimed at the table's row point `r[..n]`.
//!
//! Under route 2 a member's height, its columns' ordinal and their placement are data
//! (descriptor cells), so each member contributes its share by one routine at the kind's width:
//! [`emit_member_share`] (D-ROUTE2-KINDS slices 5a / 5b in production form). A member's columns
//! are contiguous in the group's order and are cut at polynomial boundaries into pieces `(poly,
//! start, width)`; a piece's weight is the carry-safe run weight ([`emit_run_weight`]) over the
//! high coordinates times the counted `eq(r, at_low)`, its claim `γ^{ord0}·(S[a + w] − S[a])`
//! over the member's prefix sums. The group's opening is the sum of its members' shares; the
//! chain that produces `at` is not here (D6).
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

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::whir_transcript::WhirTranscript;
use crate::tables::types::{FE, FEE};

/// `γ^e` for `0 ≤ e < 2^bits`: `Π (1 + bit_k·(γ^(2^k) − 1))`, the bits recomposed into `e`
/// (BITDEC alone binds only the low bits it returns, so a larger `e` would take `γ^(e mod 2^bits)`).
pub(crate) fn emit_pow_bits(b: &mut LfmBuilder, gamma: Ext, e: Felt, bits: usize) -> Ext {
    let eb = b.bit_dec(e, bits);
    let mut back = b.felt_const(FE::zero());
    for (k, bit) in eb.iter().enumerate() {
        let w = b.felt_const(FE::from(1u64 << k));
        back = b.mul_add(bit.as_felt(), w, back);
    }
    b.assert_eq(back, e);
    let one = b.ext_const(&FEE::one());
    let mut pw = one;
    let mut gk = gamma;
    for (k, bit) in eb.iter().enumerate() {
        let m1 = b.esub(gk, one);
        let f = b.emul_base(m1, bit.as_felt());
        let f = b.eadd(one, f);
        pw = b.emul(pw, f);
        if k + 1 < bits {
            gk = b.emul(gk, gk);
        }
    }
    pw
}

/// D-ROUTE2-KINDS slice 2: the carry-safe weight of one run piece of a stacked polynomial, with
/// the piece's place as data. `at_high` = the stack's high coordinates (most significant first,
/// `p` of them, the piece's columns at height `n_stack − p`), `start` = the first column's
/// subcube index (`offset >> h`, `p` bits), `width` = its column count (`p + 1` bits), `ordinal`
/// = its first column's batching index (`ord_bits` bits). Returns
/// `γ^ordinal · Σ_{j < width, start + j < 2^p} γ^j · eq(bits(start + j), at_high)`: a low-to-high
/// scan over four states (address carry, `j < width` so far), each bit's factor `at` or `1 − at`
/// from the sum bit, `γ^(2^k)` when `j`'s bit is one. No inverse of γ; γ = 0 keeps γ⁰ = 1.
#[allow(clippy::too_many_lines)]
pub(crate) fn emit_run_weight(
    b: &mut crate::lfm::builder::LfmBuilder,
    at_high: &[crate::lfm::builder::Ext],
    gamma: crate::lfm::builder::Ext,
    start: crate::lfm::builder::Felt,
    width: crate::lfm::builder::Felt,
    ordinal: crate::lfm::builder::Felt,
    ord_bits: usize,
) -> crate::lfm::builder::Ext {
    use crate::lfm::builder::Ext;
    use crate::tables::types::FEE;
    let p = at_high.len();
    let sb = b.bit_dec(start, p);
    let wb = b.bit_dec(width, p + 1);
    let ob = b.bit_dec(ordinal, ord_bits);
    // Review R-ROUTE2-PHASEC-LEAF (1): start and width recomposed from their bits (BITDEC binds
    // only the low bits it returns), as the ordinal below and the polynomial cell.
    for (bits, x) in [(&sb, start), (&wb, width)] {
        let mut back = b.felt_const(FE::zero());
        for (k, bit) in bits.iter().enumerate() {
            let w = b.felt_const(FE::from(1u64 << k));
            back = b.mul_add(bit.as_felt(), w, back);
        }
        b.assert_eq(back, x);
    }
    // The ordinal recomposed from its bits (BITDEC binds only the low bits it returns).
    {
        let mut back = b.felt_const(FE::zero());
        for (k, bit) in ob.iter().enumerate() {
            let w = b.felt_const(FE::from(1u64 << k));
            back = b.mul_add(bit.as_felt(), w, back);
        }
        b.assert_eq(back, ordinal);
    }
    let one = b.ext_const(&FEE::one());
    let zero = b.ext_const(&FEE::zero());
    // v[c][l]: carry c out of the bits so far, l = (j's low bits < width's low bits).
    let mut v: [[Option<Ext>; 2]; 2] = [[Some(one), None], [None, None]];
    let mut g = gamma;
    let add = |b: &mut crate::lfm::builder::LfmBuilder, x: Option<Ext>, y: Option<Ext>| match (x, y)
    {
        (Some(x), Some(y)) => Some(b.eadd(x, y)),
        (x, None) => x,
        (None, y) => y,
    };
    for k in 0..p {
        let a = at_high[p - 1 - k];
        let (s_, u_) = (sb[k].as_felt(), wb[k].as_felt());
        // e(s) = (1 − a) + s·(2a − 1), e(1 − s) = 1 − e(s).
        let a2 = b.eadd(a, a);
        let d = b.esub(a2, one);
        let na = b.esub(one, a);
        let sd = b.emul_base(d, s_);
        let fs = b.eadd(na, sd);
        let fn_ = b.esub(one, fs);
        let (fs_g, fn_g) = (b.emul(fs, g), b.emul(fn_, g));
        // The factor of (carry c, j's bit): the sum bit is s ⊕ j ⊕ c.
        let factor = |c: usize, j: usize| match (c ^ j, j) {
            (0, 0) => fs,
            (0, _) => fs_g,
            (_, 0) => fn_,
            _ => fn_g,
        };
        let t = |b: &mut crate::lfm::builder::LfmBuilder, c: usize, l: usize, j: usize| {
            v[c][l].map(|x| b.emul(x, factor(c, j)))
        };
        // Destinations: carry c' = c when j = c, else s; l' = u when j = l, else 1 − j.
        let a_0u = t(b, 0, 0, 0);
        let a_01 = t(b, 0, 1, 0);
        let a_10 = t(b, 1, 0, 1);
        let a_1u = t(b, 1, 1, 1);
        let x = t(b, 1, 0, 0);
        let y = t(b, 0, 1, 1);
        let a_su = add(b, x, y);
        let a_s1 = t(b, 1, 1, 0);
        let a_s0 = t(b, 0, 0, 1);
        let split = |b: &mut crate::lfm::builder::LfmBuilder, x: Option<Ext>, bit| {
            x.map(|x| {
                let hi = b.emul_base(x, bit);
                (b.esub(x, hi), hi)
            })
            .map_or((None, None), |(lo, hi)| (Some(lo), Some(hi)))
        };
        let (q_su, p_su) = split(b, a_su, s_);
        let (q_s1, p_s1) = split(b, a_s1, s_);
        let (q_s0, p_s0) = split(b, a_s0, s_);
        let b0u = add(b, a_0u, q_su);
        let b1u = add(b, a_1u, p_su);
        let (b0_ge, b0_lt) = split(b, b0u, u_);
        let (b1_ge, b1_lt) = split(b, b1u, u_);
        let n00 = add(b, b0_ge, q_s0);
        let n01 = add(b, b0_lt, a_01);
        let n01 = add(b, n01, q_s1);
        let n10 = add(b, b1_ge, a_10);
        let n10 = add(b, n10, p_s0);
        let n11 = add(b, b1_lt, p_s1);
        v = [[n00, n01], [n10, n11]];
        if k + 1 < p.max(ord_bits) {
            g = b.emul(g, g);
        }
    }
    // width = 2^p (its bit p) takes every in-range j.
    let lt = v[0][1].unwrap_or(zero);
    let all = v[0][0].map(|x| b.emul_base(x, wb[p].as_felt()));
    let run = add(b, Some(lt), all).expect("a value");
    // γ^ordinal = Π (1 + bit·(γ^(2^k) − 1)).
    let mut pw = one;
    let mut gk = gamma;
    for (k, bit) in ob.iter().enumerate() {
        let m1 = b.esub(gk, one);
        let f = b.emul_base(m1, bit.as_felt());
        let f = b.eadd(one, f);
        pw = b.emul(pw, f);
        if k + 1 < ord_bits {
            gk = b.emul(gk, gk);
        }
    }
    b.emul(pw, run)
}

/// A group's chain final points as one CAP table, the input every member share reads: row `q`
/// (`q < maxp`) is `cap − lo` zeros, polynomial `q`'s point left-padded with zeros to
/// `nstack_max` coordinates (most significant first), then `cap` zeros. The zeros make every
/// shifted read of [`emit_member_share`] land on a node.
#[derive(Clone, Copy)]
pub(crate) struct AtTable {
    handle: super::builder::CapHandle,
    maxp: usize,
    nstack_max: usize,
    lo: usize,
    cap: usize,
    /// Review R-ROUTE2-DESC-LEAF H1: the rows LEFT-aligned (the point at the row's first
    /// coordinates, zeros past it) and every read shifted by `h − nstack_max`, `h` this cell (the
    /// descriptor's); `None`: the rows right-aligned by the caller (a per-block height).
    shift_h: Option<Felt>,
}

impl AtTable {
    fn row(&self) -> usize {
        (self.cap - self.lo) + self.nstack_max + self.cap
    }
}

/// [`AtTable`] over `rows` (`maxp` rows of `nstack_max` coordinates each, already left-padded;
/// rows past the group's polynomials are zeros) for members of heights `lo..=cap`.
pub(crate) fn emit_at_table(
    b: &mut LfmBuilder,
    rows: &[Vec<Ext>],
    nstack_max: usize,
    lo: usize,
    cap: usize,
) -> AtTable {
    assert!(rows.len().is_power_of_two(), "maxp a power of two");
    assert!(
        lo <= cap && cap <= nstack_max,
        "heights lo..=cap in the stack"
    );
    let zero = b.ext_const(&FEE::zero()).as_cell();
    let mut nodes = Vec::with_capacity(rows.len() * (2 * cap - lo + nstack_max));
    for row in rows {
        assert_eq!(row.len(), nstack_max, "a padded point");
        nodes.extend(std::iter::repeat_n(zero, cap - lo));
        nodes.extend(row.iter().map(Ext::as_cell));
        nodes.extend(std::iter::repeat_n(zero, cap));
    }
    AtTable {
        handle: b.cap_table(&nodes),
        maxp: rows.len(),
        nstack_max,
        lo,
        cap,
        shift_h: None,
    }
}

/// Review R-ROUTE2-DESC-LEAF H1: the [`AtTable`] of a bounded chain at the DATA `(h, t)`: every
/// row is `row` ([`DataRow`], left-aligned, zero past `h`), row `q ≥ 1` gated by `live[q] = [t >
/// q]` (round 0's cells: a row past the group's polynomials is zeros, as natively), reads shifted
/// by the cell `h` ([`emit_member_weight`] constrains `h − n` to `0..=nstack_max` before it
/// indexes, so every read lands in its own row and never past `h`).
pub(crate) fn emit_at_table_at_data(
    b: &mut LfmBuilder,
    row: &DataRow,
    live: &[Felt],
    lo: usize,
    cap: usize,
    h: Felt,
    mutation: DataRowMutation,
) -> AtTable {
    let nstack_max = row.row.len();
    let rows: Vec<Vec<Ext>> = live
        .iter()
        .enumerate()
        .map(|(q, &l)| {
            if q == 0 || mutation == DataRowMutation::RowsUngated {
                row.row.clone()
            } else {
                row.row.iter().map(|&x| b.emul_base(x, l)).collect()
            }
        })
        .collect();
    let mut table = emit_at_table(b, &rows, nstack_max, lo, cap);
    table.shift_h = Some(h);
    table
}

/// One member's opening cells (descriptor data, bound by the group's descriptor): present, the
/// ordinal of its first column in the group's order, and its pieces `(poly, start, width)`: its
/// columns cut at polynomial boundaries, `start` the first column's subcube index at the member's
/// height (`offset >> n`); unused pieces have width zero.
#[derive(Clone, Debug)]
pub(crate) struct MemberOpenCells {
    pub present: Felt,
    pub ord0: Felt,
    pub pieces: Vec<[Felt; 3]>,
}

/// A test-only deviation of [`emit_member_share`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum ShareMutation {
    Honest,
    /// The member's ordinal ignored (its columns weighed from `γ^0`).
    OrdinalZero,
    /// The high coordinates read unshifted by the member's height.
    HighUnshifted,
    /// Review R-ROUTE2-SHARES M1: the table built at `lo = 1` and the presence floor dropped (the
    /// wrong fix for a one-row member: its top high coordinate is never read). The caller builds
    /// the table at `lo = 1`; the share skips the floor.
    LoOneNoFloor,
    /// Review R-ROUTE2-SHARES L1 (the caller's cells): a one-row member declared absent (presence
    /// zero, its pieces zero).
    DropHeightZero,
    /// Review R-ROUTE2-SHARES L1 (the caller's cells): a one-row member given height one.
    HeightZeroAsOne,
    /// Review R-ROUTE2-DESC-LEAF H1: a shifted table's `h − n` not range-checked before the reads.
    ShiftUnranged,
}

/// Review R-ROUTE2-SHARES L2: no live piece on a polynomial at or past `t` (claims are summed over
/// every polynomial, weights gated by `e_q`): `width_k·Σ_q sel_{k,q}·(1 − [t > q]) = 0` for each
/// piece, `live` = round 0's `[t > q]` cells.
pub(crate) fn emit_pieces_within_t(
    b: &mut LfmBuilder,
    claim: &MemberClaim,
    member: &MemberOpenCells,
    live: &[Felt],
) {
    let one = b.felt_const(FE::one());
    let zero = b.felt_const(FE::zero());
    for ((sel, _), &[_, _, width]) in claim.pieces.iter().zip(&member.pieces) {
        assert_eq!(sel.len(), live.len(), "a selector a polynomial slot");
        let mut past = zero;
        for (&s, &l) in sel.iter().zip(live) {
            let dead = b.sub(one, l);
            past = b.mul_add(s, dead, past);
        }
        let z = b.mul(width, past);
        b.assert_eq(z, zero);
    }
}

/// Route 2: one member's share of its group's stacked opening, per polynomial `(weight, claim)`
/// for `maxp` polynomials, at data layout. `columns` are the member's column values (its kind's
/// width `W`, the direct factor values), `r` the group's row point (`≥ cap` coordinates; the member
/// reads its first `n`), `unary` its height in unary (B1's cells, `cap` of them) admitted at
/// `lo..=cap`. Natively the member's columns `c = ord0 + j` add `γ^c·eq(corner_c,
/// at_high)·eq(r[..n], at_low)` to their polynomial's weight and `γ^c·v_j` to its claim.
///
/// - At `lo ≥ 1`, `[n ≥ lo]` is asserted equal to `present` (an absent member has height zero); at
///   `lo = 0` (a one-row kind admitted) no floor is asserted. The pieces' widths sum to
///   `present·W`; a piece's polynomial is recomposed from its bits and bounded by `maxp − 1`
///   ([`emit_at_most`]) before it scales a table index.
/// - Piece `k` (columns `a..a + w` of the member): its polynomial's row of `at` read at computed
///   indices: the high coordinates `[0]·(n − lo) ‖ at[..nstack_max − n]` (`nstack_max − lo` of
///   them, the run weight's `p`), the low ones `at[nstack_max − n + x]` (counted by `[n > x]`);
///   weight `emit_run_weight(at_high, γ, start, w, ord0 + a) · eq_counted(r, at_low)`, claim
///   `γ^{ord0}·(S[a + w] − S[a])` over the prefix sums `S[i] = Σ_{j<i} γ^j·v_j`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_member_share(
    b: &mut LfmBuilder,
    at: &AtTable,
    gamma: Ext,
    columns: &[Ext],
    r: &[Ext],
    unary: &[Felt],
    member: &MemberOpenCells,
    ord_bits: usize,
    mutation: ShareMutation,
) -> (Vec<Ext>, Vec<Ext>) {
    let claim = emit_member_claim(
        b,
        at.maxp,
        (at.lo, at.cap),
        gamma,
        columns,
        unary,
        member,
        ord_bits,
        mutation,
    );
    let weights = emit_member_weight(b, at, gamma, &claim, r, unary, member, ord_bits, mutation);
    (weights, claim.claims)
}

/// The claim half of [`emit_member_share`] (everything that does not read the chain's point, so
/// it can run BEFORE the chain that consumes the claimed sum): the height, the presence floor at
/// `lo ≥ 1`, the prefix sums, `γ^{ord0}`, each piece's polynomial selector and column range, the per-polynomial
/// claims and the width check. [`emit_member_weight`] finishes the share from it at the chain's
/// point.
pub(crate) struct MemberClaim {
    /// Per polynomial (`maxp`): `Σ_k [poly_k = q]·γ^{ord0}·(S[a_k + w_k] − S[a_k])`.
    pub claims: Vec<Ext>,
    /// The member's height `n = Σ unary`.
    n: Felt,
    /// Per piece: its polynomial's selector over `maxp`, and its first column `a_k` in the member.
    pieces: Vec<(Vec<Felt>, Felt)>,
}

/// [`MemberClaim`] of one member (see [`emit_member_share`] for the cells).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_member_claim(
    b: &mut LfmBuilder,
    maxp: usize,
    (lo, cap): (usize, usize),
    gamma: Ext,
    columns: &[Ext],
    unary: &[Felt],
    member: &MemberOpenCells,
    ord_bits: usize,
    mutation: ShareMutation,
) -> MemberClaim {
    assert_eq!(unary.len(), cap, "a height cell a row variable");
    assert!(maxp.is_power_of_two(), "maxp a power of two");
    let pbits = maxp.trailing_zeros() as usize;
    let zero = b.ext_const(&FEE::zero());
    let one = b.ext_const(&FEE::one());
    let one_f = b.felt_const(FE::one());
    let zero_f = b.felt_const(FE::zero());
    // The presence floor `[n ≥ lo] = present`; at `lo = 0` (a kind of one row, height 0, is
    // admitted: P groups carry one) the unary cells cannot carry presence, which is then bound by
    // the width check (`a = present·W` below), the tuple program's partition walk
    // ([`emit_member_partition`]) and the descriptor; the per-block bounded run calls no walk.
    if lo >= 1 && mutation != ShareMutation::LoOneNoFloor {
        b.assert_eq(unary[lo - 1], member.present);
    }
    let mut n = zero_f;
    for &u in unary {
        n = b.add(n, u);
    }
    // Prefix sums of the member's batched columns.
    let pw = super::whir_poly::emit_challenge_powers(b, gamma, columns.len());
    let mut acc = zero;
    let mut prefix = vec![zero.as_cell()];
    for (p, v) in pw.iter().zip(columns) {
        acc = b.emul_add(*p, *v, acc);
        prefix.push(acc.as_cell());
    }
    let sums = b.cap_table(&prefix);
    let g0 = if mutation == ShareMutation::OrdinalZero {
        one
    } else {
        emit_pow_bits(b, gamma, member.ord0, ord_bits)
    };
    let mut a = zero_f;
    let mut claims = vec![zero; maxp];
    let mut pieces = Vec::with_capacity(member.pieces.len());
    for &[poly, _start, width] in &member.pieces {
        // Review R-ROUTE2-SHARES L2: the polynomial cell recomposed from its bits and at most
        // `maxp − 1` BEFORE `poly · row` scales an AtTable index (BITDEC alone binds only the low
        // bits it returns).
        let bits = emit_at_most(b, poly, maxp - 1, pbits.max(1));
        let sel: Vec<Felt> = (0..maxp)
            .map(|q| {
                let mut s = one_f;
                for (k, bit) in bits.iter().enumerate().take(pbits) {
                    let x = bit.as_felt();
                    let f = if (q >> k) & 1 == 1 {
                        x
                    } else {
                        b.sub(one_f, x)
                    };
                    s = b.mul(s, f);
                }
                s
            })
            .collect();
        let hi = b.add(a, width);
        let s_hi = b.cap_read_at(sums, hi).as_ext();
        let s_lo = b.cap_read_at(sums, a).as_ext();
        let diff = b.esub(s_hi, s_lo);
        let ck = b.emul(g0, diff);
        for q in 0..maxp {
            let y = b.emul_base(ck, sel[q]);
            claims[q] = b.eadd(claims[q], y);
        }
        pieces.push((sel, a));
        a = hi;
    }
    let w = b.felt_const(FE::from(columns.len() as u64));
    let total = b.mul(member.present, w);
    b.assert_eq(a, total);
    MemberClaim { claims, n, pieces }
}

/// The weight half of [`emit_member_share`]: per polynomial (`at.maxp`) the member's weight at the
/// chain's point (`at`), from its [`MemberClaim`] (the same height, selectors and column ranges).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_member_weight(
    b: &mut LfmBuilder,
    at: &AtTable,
    gamma: Ext,
    claim: &MemberClaim,
    r: &[Ext],
    unary: &[Felt],
    member: &MemberOpenCells,
    ord_bits: usize,
    mutation: ShareMutation,
) -> Vec<Ext> {
    let (lo, cap) = (at.lo, at.cap);
    assert_eq!(unary.len(), cap, "a height cell a row variable");
    assert!(r.len() >= cap, "the row point");
    assert_eq!(
        claim.pieces.len(),
        member.pieces.len(),
        "the member's pieces"
    );
    let zero = b.ext_const(&FEE::zero());
    let one = b.ext_const(&FEE::one());
    let zero_f = b.felt_const(FE::zero());
    let n = claim.n;
    let ord0 = if mutation == ShareMutation::OrdinalZero {
        zero_f
    } else {
        member.ord0
    };
    let row = b.felt_const(FE::from(at.row() as u64));
    let pfix = at.nstack_max - lo;
    // Review R-ROUTE2-DESC-LEAF H1: a left-aligned table's reads move by `h − nstack_max`; `d = h
    // − n` is an index computed from data, constrained to `0..=nstack_max` BEFORE any read (with
    // `poly < maxp` and the constant offsets every read then lands in the row of `poly`, and a
    // low read at `d + x`, `x < n`, below `h`).
    let shift = at.shift_h.map(|h| {
        if mutation != ShareMutation::ShiftUnranged {
            let d = b.sub(h, n);
            let nbits = (usize::BITS - at.nstack_max.leading_zeros()) as usize;
            let _ = emit_at_most(b, d, at.nstack_max, nbits);
        }
        let m = b.felt_const(FE::from(at.nstack_max as u64));
        b.sub(h, m)
    });
    let mut acc_w = vec![zero; at.maxp];
    for (&[poly, start, width], (sel, a)) in member.pieces.iter().zip(&claim.pieces) {
        let base = b.mul(poly, row);
        let base = match shift {
            Some(s) => b.add(base, s),
            None => base,
        };
        let read = |b: &mut LfmBuilder, idx: Felt| b.cap_read_at(at.handle, idx).as_ext();
        // High: node `(cap − lo) + x − (n − lo)` = `cap + x − n` of the row.
        let high_at = if mutation == ShareMutation::HighUnshifted {
            let z = b.felt_const(FE::from((cap - lo) as u64));
            b.add(base, z)
        } else {
            let c = b.felt_const(FE::from(cap as u64));
            let t = b.add(base, c);
            b.sub(t, n)
        };
        let at_high: Vec<Ext> = (0..pfix)
            .map(|x| {
                let xc = b.felt_const(FE::from(x as u64));
                let idx = b.add(high_at, xc);
                read(b, idx)
            })
            .collect();
        // Low: node `(cap − lo) + nstack_max − n + x`.
        let low_at = {
            let c = b.felt_const(FE::from((cap - lo + at.nstack_max) as u64));
            let t = b.add(base, c);
            b.sub(t, n)
        };
        let mut low = one;
        for (x, (&rx, &act)) in r.iter().zip(unary).enumerate() {
            let xc = b.felt_const(FE::from(x as u64));
            let idx = b.add(low_at, xc);
            let ax = read(b, idx);
            let e = super::whir_poly::emit_eq_eval(b, &[rx], &[ax]);
            let m = b.esub(e, one);
            let f = b.emul_base(m, act);
            let f = b.eadd(one, f);
            low = b.emul(low, f);
        }
        let ordk = b.add(ord0, *a);
        let run = emit_run_weight(b, &at_high, gamma, start, width, ordk, ord_bits);
        let wk = b.emul(run, low);
        for q in 0..at.maxp {
            let x = b.emul_base(wk, sel[q]);
            acc_w[q] = b.eadd(acc_w[q], x);
        }
    }
    acc_w
}

/// The host's pieces of a member (columns `ord0..ord0 + cols` of `layout`, at height `n`): its
/// columns cut at polynomial boundaries, `(poly, offset >> n, count)`. What the verifier derives
/// for the descriptor from the admitted statement.
pub(crate) fn member_pieces(
    layout: &multilinear::stacking::StackedLayout,
    ord0: usize,
    cols: usize,
    n: usize,
) -> Vec<(usize, usize, usize)> {
    let pl = layout.placements();
    let mut out = Vec::new();
    let mut c = ord0;
    while c < ord0 + cols {
        let mut e = c;
        while e < ord0 + cols && pl[e].poly == pl[c].poly {
            e += 1;
        }
        out.push((pl[c].poly, pl[c].offset >> n, e - c));
        c = e;
    }
    out
}

/// A member contributes at most one contiguous piece to each polynomial of its group's stack.
pub(crate) const MEMBER_PIECES: usize = crate::block_whir::slot_plan::MAXP;

/// Words a slot's member record takes: its first ordinal, then [`MEMBER_PIECES`] pieces
/// `(poly, start, width)` (an absent slot's are zeros, as are unused pieces).
pub(crate) const MEMBER_RECORD_WORDS: usize = 1 + 3 * MEMBER_PIECES;

/// D-ROUTE2-OPENINGS piece 8b (host): the member record of every slot of `schedule` (B1's records
/// order: groups in class order, each group's class list): a present slot's member's first column
/// in the group's layout order (`ord0`, the column count of the earlier members) and its pieces
/// ([`member_pieces`] over the group's `global_layout`). What the verifier derives from the
/// admitted statement for descriptor v4. A named refusal past [`MEMBER_PIECES`].
pub(crate) fn member_record(
    frame: &crate::block_whir::BlockFrame,
    schedule: &crate::block_whir::slot_plan::SlotSchedule,
) -> Result<Vec<u64>, String> {
    member_record_of(
        &frame.sizes,
        &frame.order,
        &frame.stack_layouts,
        &frame.shapes,
        schedule,
    )
}

/// [`member_record`] from the parts it reads (the admission core's caller passes its own
/// layouts): the group sizes, the stated order, each group's stack and every table's shape.
pub(crate) fn member_record_of(
    sizes: &[usize],
    order: &[usize],
    stack_layouts: &[multilinear::stacking::StackedLayout],
    shapes: &[(usize, usize)],
    schedule: &crate::block_whir::slot_plan::SlotSchedule,
) -> Result<Vec<u64>, String> {
    let mut out: Vec<u64> = Vec::new();
    let mut at = 0usize;
    let mut first_slot = 0usize;
    for (g, &size) in sizes.iter().enumerate() {
        let class = schedule
            .classes
            .chars()
            .nth(g)
            .ok_or_else(|| format!("route 2: group {g}: no class"))?;
        let slots: usize = crate::block_whir::slot_plan::class_list(class)
            .iter()
            .map(|(_, n)| n)
            .sum();
        let members = &order[at..at + size];
        let layout = &stack_layouts[g];
        let map = &schedule.member_slots[g];
        let mut rec = vec![0u64; slots * MEMBER_RECORD_WORDS];
        let mut ord = 0usize;
        for (i, &air) in members.iter().enumerate() {
            let (w, n) = shapes[air];
            let slot = map[i]
                .checked_sub(first_slot)
                .filter(|&x| x < slots)
                .ok_or_else(|| format!("route 2: group {g}: member {i} outside its slots"))?;
            let pieces = member_pieces(layout, ord, w, n);
            if pieces.len() > MEMBER_PIECES {
                return Err(format!(
                    "route 2: group {g} member {i}: {} pieces, past the entry's {MEMBER_PIECES}",
                    pieces.len()
                ));
            }
            let r = &mut rec[slot * MEMBER_RECORD_WORDS..(slot + 1) * MEMBER_RECORD_WORDS];
            r[0] = ord as u64;
            for (k, (poly, start, width)) in pieces.into_iter().enumerate() {
                r[1 + 3 * k..4 + 3 * k].copy_from_slice(&[poly as u64, start as u64, width as u64]);
            }
            ord += w;
        }
        out.extend(rec);
        at += size;
        first_slot += slots;
    }
    Ok(out)
}

#[cfg(test)]
#[test]
fn route2_member_record_admits_a_piece_in_each_polynomial() {
    use crate::block_whir::slot_plan::SlotSchedule;
    use multilinear::stacking::StackedLayout;

    let layout = StackedLayout::build(&[1; 7], 2).expect("four stack polynomials");
    assert_eq!(layout.num_polys(), 4);
    let schedule = SlotSchedule {
        classes: "F".into(),
        records: Vec::new(),
        digest: [0; multilinear::whir_hash::WHIR_DIGEST_BYTES],
        member_slots: vec![vec![0]],
    };
    let words = member_record_of(&[1], &[0], &[layout], &[(7, 1)], &schedule)
        .expect("all four pieces fit the member record");
    assert_eq!(MEMBER_RECORD_WORDS, 13);
    assert_eq!(
        &words[..MEMBER_RECORD_WORDS],
        &[0, 0, 0, 2, 1, 0, 2, 2, 0, 2, 3, 0, 1]
    );
    assert!(words[MEMBER_RECORD_WORDS..].iter().all(|&w| w == 0));
}

/// A slot's member cells read from descriptor v4's member record (the presence is B1's cell).
#[derive(Clone, Debug)]
pub(crate) struct MemberRecordCells {
    pub ord0: Felt,
    pub pieces: Vec<[Felt; 3]>,
}

/// Level 1's member record for the class sequence `classes` from arena words `*at..`
/// ([`member_record`]'s layout): each slot's ordinal and pieces as hinted cells, returned with the
/// words to hash. Nothing else is asserted here: the cells are bound by the descriptor digest the
/// verifier compares, and their consumers range-check what they use (the pieces' polynomial bits
/// and run bounds in [`emit_member_share`], the ordinal by the stream table's size).
pub(crate) fn emit_member_record_cells(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    classes: &str,
) -> (Vec<MemberRecordCells>, Vec<Felt>) {
    let slots: usize = classes
        .chars()
        .map(|c| {
            crate::block_whir::slot_plan::class_list(c)
                .iter()
                .map(|(_, n)| n)
                .sum::<usize>()
        })
        .sum();
    let mut cells = Vec::with_capacity(slots);
    let mut words = Vec::with_capacity(slots * MEMBER_RECORD_WORDS);
    for _ in 0..slots {
        let mut felt = || {
            let f = b.hint_felt(arena, *at);
            *at += 1;
            words.push(f);
            f
        };
        let ord0 = felt();
        let pieces = (0..MEMBER_PIECES)
            .map(|_| [felt(), felt(), felt()])
            .collect();
        cells.push(MemberRecordCells { ord0, pieces });
    }
    (cells, words)
}

/// A test-only deviation of [`emit_opening_entry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum EntryMutation {
    Honest,
    /// Every member slot counted, present or not.
    AbsorbAll,
    /// The member partition not walked ([`emit_member_partition`]).
    NoPartition,
    /// An absent slot's ordinal and pieces not asserted zero.
    AbsentFree,
    /// The round-1 walk: one flat table of `(presence, ordinal, width)` records read at `3s`,
    /// `3s + 1`, `3s + 2` (a triple can start inside a record: review R-ROUTE2-8C-R2).
    FlatTable,
    /// Review R-ROUTE2-WALK: one partition check dropped each: live booleanity,
    NoLiveBool,
    /// the prefix (monotonicity),
    NoMonotone,
    /// presence on a live step,
    NoPresentOnLive,
    /// the final position = count.
    NoFinalCount,
}

/// A group's member slots for its opening: each slot's descriptor cells (B1's presence, v4's
/// ordinal and pieces) and its kind's compiled width (a program constant, `≥ 1`).
pub(crate) type OpeningSlot<'a> = (&'a MemberOpenCells, usize);

/// Review R-ROUTE2-8C (high): the descriptor's member cells bind the group's column stream.
/// With `count = Σ_s present_s·W_s`:
///
/// - presence is boolean, and an absent slot's ordinal and every piece cell are zero (canonical
///   absent metadata; [`emit_member_columns`] gates its reads);
/// - the present slots' starts are a disjoint partition of `[0, count)` in which slot `s` covers
///   `[ord0_s, ord0_s + W_s)`: a walk over `S` steps (`walk[i]` a slot index, `live` the unary
///   `[i < present slots]`, both the packer's) reads slot `walk[i]`'s `(present, ord0, W)` from
///   three lookup tables (one a field, each read at the same index, so the index is a row `0..S`
///   and the three words are one record), asserts on a live step that the slot is present and starts at the
///   running position, and advances the position by its width; the position after the walk is
///   `count`. Positions rise on every live step (each `W ≥ 1`), so no slot is visited twice; the
///   visited slots are present and their widths sum to every present slot's, so every present
///   slot is visited: the starts tile `[0, count)`.
///
/// The SAME cells feed the count, the stream reads and the member shares. Which slot holds which
/// columns (the member order) is the descriptor's, bound by its digest at the outer verifier
/// (the verifier rebuilds it from the admitted statement); this walk makes any accepted record a
/// partition. Returns `count`.
pub(crate) fn emit_member_partition(
    b: &mut LfmBuilder,
    slots: &[OpeningSlot<'_>],
    walk: &[Felt],
    live: &[Felt],
    mutation: EntryMutation,
) -> Felt {
    assert_eq!(walk.len(), slots.len(), "one walk step a slot");
    assert_eq!(live.len(), slots.len(), "one liveness cell a step");
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    let mut count = zero;
    let mut nodes: Vec<super::builder::Cell> = Vec::with_capacity(3 * slots.len());
    for &(cells, width) in slots {
        assert!(width >= 1, "a kind's width");
        let present = if mutation == EntryMutation::AbsorbAll {
            one
        } else {
            cells.present
        };
        let not = b.sub(one, cells.present);
        let z = b.mul(cells.present, not);
        b.assert_eq(z, zero);
        if mutation != EntryMutation::AbsentFree {
            for &x in std::iter::once(&cells.ord0).chain(cells.pieces.iter().flatten()) {
                let z = b.mul(x, not);
                b.assert_eq(z, zero);
            }
        }
        let w = b.felt_const(FE::from(width as u64));
        count = b.mul_add(present, w, count);
        nodes.extend([cells.present.as_cell(), cells.ord0.as_cell(), w.as_cell()]);
    }
    if mutation == EntryMutation::NoPartition {
        return count;
    }
    // Three tables, one a field, each read at the SAME slot index: a read authenticates its
    // index as one of the table's rows `0..S`, so the three words are one slot's record.
    let field = |k: usize| -> Vec<super::builder::Cell> {
        nodes.iter().skip(k).step_by(3).copied().collect()
    };
    let tables = [
        b.cap_table(&field(0)),
        b.cap_table(&field(1)),
        b.cap_table(&field(2)),
    ];
    let flat = (mutation == EntryMutation::FlatTable).then(|| b.cap_table(&nodes));
    let three = b.felt_const(FE::from(3u64));
    let mut pos = zero;
    for (i, (&s, &l)) in walk.iter().zip(live).enumerate() {
        if mutation != EntryMutation::NoLiveBool {
            let not = b.sub(one, l);
            let z = b.mul(l, not);
            b.assert_eq(z, zero);
        }
        if i > 0 && mutation != EntryMutation::NoMonotone {
            let rise = b.sub(one, live[i - 1]);
            let z = b.mul(rise, l);
            b.assert_eq(z, zero);
        }
        // The tables' nodes are base cells (each slot's presence, ordinal and width): a read is
        // the node's word, so a base felt.
        let (present, ord0, width) = match flat {
            None => {
                let mut read = |t| Felt(b.cap_read_at(t, s).addr());
                (read(tables[0]), read(tables[1]), read(tables[2]))
            }
            Some(table) => {
                let at = b.mul(s, three);
                let present = Felt(b.cap_read_at(table, at).addr());
                let at1 = b.add(at, one);
                let ord0 = Felt(b.cap_read_at(table, at1).addr());
                let at2 = b.add(at1, one);
                (present, ord0, Felt(b.cap_read_at(table, at2).addr()))
            }
        };
        // Live: present, starting at the running position.
        if mutation != EntryMutation::NoPresentOnLive {
            let off = b.sub(present, one);
            let z = b.mul(l, off);
            b.assert_eq(z, zero);
        }
        let off = b.sub(ord0, pos);
        let z = b.mul(l, off);
        b.assert_eq(z, zero);
        pos = b.mul_add(l, width, pos);
    }
    if mutation != EntryMutation::NoFinalCount {
        b.assert_eq(pos, count);
    }
    count
}

/// D-ROUTE2-OPENINGS piece 8 (the opening's entry), corrected by review R-ROUTE2-8C: natively
/// the group's fork right after phase C's constraint sumcheck appends every phase-C factor value
/// in member order and then the columns in layout (member) order, and draws `γ`
/// ([`emit_carried_absorb`]: in the unshifted release both occurrences are the column stream).
/// The layout order is the group's MEMBER order (canonical, height-descending), each member's
/// columns contiguous (`global_layout`), which differs from the kind-major slot order in most F
/// groups and every P and W group (census `route2_member_order_vs_slot_order`). So the arena holds
/// the stream as that native order (the first half of `doubled`, under the lookup table `table`
/// of [`emit_stream_table`]) and the count is the members' partition's
/// ([`emit_member_partition`]); each slot's consumers read its columns at its first ordinal
/// ([`emit_member_columns`]). The carried chain's `γ′` follows at once ([`emit_answer_share`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_opening_entry(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    stream: &StreamTable,
    slots: &[OpeningSlot<'_>],
    walk: &[Felt],
    live: &[Felt],
    mutation: EntryMutation,
) -> Ext {
    let count = emit_member_partition(b, slots, walk, live, mutation);
    emit_carried_absorb(b, transcript, stream, count, CarriedMutation::Honest)
}

/// A group's doubled column stream and the ONE lookup table built from exactly those cells
/// ([`emit_stream_table`]): the copy check ([`emit_carried_absorb`]) and every live read
/// ([`emit_member_columns`]) take this, so no caller can pair a slice with another slice's table.
pub(crate) struct StreamTable {
    doubled: Vec<Ext>,
    handle: super::builder::CapHandle,
}

impl StreamTable {
    /// The stream's cells (`2·nmax`; the first `nmax` the member-ordered columns).
    pub(crate) fn doubled(&self) -> &[Ext] {
        &self.doubled
    }
}

/// The lookup table of a group's doubled column stream: one table a group.
pub(crate) fn emit_stream_table(b: &mut LfmBuilder, doubled: &[Ext]) -> StreamTable {
    let cells: Vec<super::builder::Cell> = doubled.iter().map(|e| e.as_cell()).collect();
    StreamTable {
        doubled: doubled.to_vec(),
        handle: b.cap_table(&cells),
    }
}

/// A slot's `width` columns from the group's stream table at its first ordinal `ord0` (a
/// descriptor cell): one indexed read a column, gated by `present` (an absent slot's ordinal is
/// zero, so its reads alias another member's live columns: each consumer gets zero instead).
/// Every index is in the table before the lookup: a present slot reads `[ord0, ord0 + W) ⊆ [0, C)`
/// (the partition) and an absent one cell 0 for every column (review R-ROUTE2-SLOTS H1, which
/// replaced the former emission assert `W ≤ 2·nmax`, R-ROUTE2-8C-R2).
pub(crate) fn emit_member_columns(
    b: &mut LfmBuilder,
    stream: &StreamTable,
    present: Felt,
    ord0: Felt,
    width: usize,
) -> Vec<Ext> {
    // Review R-ROUTE2-SLOTS H1: column `j` is read at `ord0 + present·j`, so an ABSENT slot (its
    // ordinal zero: the partition asserts it) reads cell 0 for every column, in range whatever its
    // width (an absent KECCAK_RND, 1,480 wide, over D7's tight F stream of 2·334 cells), and the
    // value is multiplied by presence = 0. A present slot reads `[ord0, ord0 + W) ⊆ [0, C)` (the
    // partition), its width under its group's carried cap by `carried_caps`' named refusal; an
    // index past the table has no execution. No emission-time panic on a width.
    let table = stream.handle;
    let mut i = ord0;
    (0..width)
        .map(|j| {
            if j > 0 {
                i = b.add(i, present);
            }
            let v = b.cap_read_at(table, i).as_ext();
            b.emul_base(v, present)
        })
        .collect()
}

/// The claimed half of [`emit_opening_closing`]: `answers + Σ_q claim_q` (the chain's entry
/// claim, needed before the chain runs).
pub(crate) fn emit_opening_claimed(b: &mut LfmBuilder, claims: &[Ext], answers: Ext) -> Ext {
    let mut claimed = answers;
    for &c in claims {
        claimed = b.eadd(claimed, c);
    }
    claimed
}

/// D-ROUTE2-OPENINGS piece 8 (the opening's closing): the group's claimed sum and its weight at
/// the chain's data point from the members' per-polynomial shares ([`emit_member_share`]
/// summed), the answers' share ([`emit_answer_share`]), round 0's `e_p` (zero past `t`; `e_0 =
/// 1` for one polynomial) and `eq(z, data)` of the commit OOD point: claimed `Σ_q claim_q +
/// Σ_p [t > p]·γ′^(p+1)·a_p`, weight `Σ_q e_q·w_q + eq(z, data)·Σ_q e_q·γ′^(q+1)` (natively the
/// grouped run's closure in `emit_stacked_verify_chains`; a singleton's `w_0 + γ′·eq`).
pub(crate) fn emit_opening_closing(
    b: &mut LfmBuilder,
    weights: &[Ext],
    claims: &[Ext],
    answers: Ext,
    gamma_p: Ext,
    eqs: &[Ext],
    eq_ood: Ext,
) -> (Ext, Ext) {
    assert_eq!(weights.len(), eqs.len());
    assert_eq!(claims.len(), eqs.len());
    let claimed = emit_opening_claimed(b, claims, answers);
    let zero = b.ext_const(&FEE::zero());
    let mut weight = zero;
    let mut scale_sum = zero;
    let mut scale = gamma_p;
    for (q, (&e, &w)) in eqs.iter().zip(weights).enumerate() {
        weight = b.emul_add(e, w, weight);
        scale_sum = b.emul_add(e, scale, scale_sum);
        if q + 1 < eqs.len() {
            scale = b.emul(scale, gamma_p);
        }
    }
    let weight = b.emul_add(eq_ood, scale_sum, weight);
    (claimed, weight)
}

/// A test-only deviation of [`emit_stream_absorb`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum StreamMutation {
    Honest,
    /// The widest stream hashed whatever the count.
    FixedCount,
    /// The final block finalized at 64 bytes whatever the count.
    FullFinal,
    /// The final block read one block late (and its chaining value with it).
    LateBlock,
    /// The final block read one block early.
    EarlyBlock,
    /// Only the chaining value read one block late (the raw block at its place).
    LateCv,
    /// Only the raw final block read one block late (the chaining value at its place).
    LateRaw,
    /// Only the chaining value read one block early.
    EarlyCv,
    /// Only the raw final block read one block early.
    EarlyRaw,
    /// The count's bits not recomposed and its bound not checked: only its low bits are bound
    /// (BITDEC returns the low bits of a canonical decomposition).
    TruncateCount,
    /// The final block's index from the count's quotient at the wrong weight (`count >> 4`).
    WrongQuotient,
    /// The final block's offset by the residue rotated one place.
    WrongResidue,
    /// `count ≥ 2` not asserted.
    NoLowerBound,
    /// The final compression without `ROOT`.
    NoRootFlag,
    /// The final block's halves past the live length not masked.
    NoMask,
}

/// `0 ≤ x ≤ max`: the low `nbits` bits of `x` (returned, low to high) recompose it, and those of
/// `max − x` recompose that (`2^nbits > max`, far below the field's order: neither wraps). BITDEC
/// alone binds only the bits it returns, not the value's range.
pub(crate) fn emit_at_most(b: &mut LfmBuilder, x: Felt, max: usize, nbits: usize) -> Vec<Bit> {
    assert!(nbits < 63 && (max >> nbits) == 0, "2^nbits above max");
    let recompose = |b: &mut LfmBuilder, v: Felt| -> Vec<Bit> {
        let bits = b.bit_dec(v, nbits);
        let mut acc = b.felt_const(FE::zero());
        for (k, bit) in bits.iter().enumerate() {
            let w = b.felt_const(FE::from(1u64 << k));
            acc = b.mul_add(bit.as_felt(), w, acc);
        }
        b.assert_eq(acc, v);
        bits
    };
    let bits = recompose(b, x);
    let m = b.felt_const(FE::from(max as u64));
    let slack = b.sub(m, x);
    let _ = recompose(b, slack);
    bits
}

/// A test-only deviation of [`emit_carried_absorb`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum CarriedMutation {
    Honest,
    /// One occurrence of the columns hashed (count `C`): in the unshifted release the same bytes
    /// as dropping the pending phase-C factor values (`DropPendingFactors`).
    SingleCopy,
    /// The second occurrence not checked against the first.
    NoCopyCheck,
    /// A squeeze between the factor occurrence and the column occurrence (two segments).
    ExtraSqueeze,
}

/// Review R-ROUTE2-8C (blocker): the carried opening's entry. Natively the group's fork, right
/// after phase C's constraint sumcheck (a draw: the 32-byte seed pending), appends every phase-C
/// factor value in member order (each member's factors in its factor order), then, with no
/// reduction (no shifted member: admission refuses one) and no transcript operation between,
/// the carried stacked verifier appends the columns in layout (member) order and draws `γ`. A
/// table's factors are its columns at offset zero, recorded together (`TraceLeaves::record`: a
/// new column and its one factor slot at once), so the factor occurrence IS the column stream and
/// `γ` hashes `seed ‖ stream ‖ stream`, `32 + 48·C` bytes, as ONE segment.
///
/// `doubled` (`2·nmax` cells) is that message after the seed: its first `nmax` cells are the
/// group's member-ordered column stream (what every consumer reads at a slot's first ordinal),
/// the rest the arena's; `count` is `C` (the caller's, from the presence cells). Here:
///
/// - `doubled[count + j] = doubled[j]` for every `j < nmax` (one indexed read of `table`, the
///   lookup table of `doubled` ([`emit_stream_table`]), a capacity column, at a running index):
///   `doubled` is `C`-periodic over `[0, C + nmax)`, so its
///   cells `[C, 2C)` are the second occurrence (the packer fills the periodic extension; past
///   `C + nmax` nothing reads a cell but dead compressions and the presence-gated reads of absent
///   slots, whose value is multiplied by zero);
/// - [`emit_stream_absorb`] hashes the first `2·C` cells after the seed and draws `γ`; its count
///   bound `2 ≤ 2·C ≤ 2·nmax` gives `1 ≤ C ≤ nmax` (a read past the table is no execution
///   either).
pub(crate) fn emit_carried_absorb(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    stream: &StreamTable,
    count: Felt,
    mutation: CarriedMutation,
) -> Ext {
    let (doubled, table) = (stream.doubled(), stream.handle);
    assert!(doubled.len().is_multiple_of(2), "the doubled stream");
    let nmax = doubled.len() / 2;
    if mutation != CarriedMutation::NoCopyCheck {
        let one = b.felt_const(FE::one());
        let mut idx = count;
        for (j, &v) in doubled.iter().enumerate().take(nmax) {
            if j > 0 {
                idx = b.add(idx, one);
            }
            let r = b.cap_read_at(table, idx).as_ext();
            b.assert_eq_ext(r, v);
        }
    }
    match mutation {
        CarriedMutation::SingleCopy => {
            emit_stream_absorb(b, tr, doubled, count, StreamMutation::Honest)
        }
        CarriedMutation::ExtraSqueeze => {
            let first = &doubled[..nmax];
            let _ = emit_stream_absorb(b, tr, first, count, StreamMutation::Honest);
            emit_stream_absorb(b, tr, first, count, StreamMutation::Honest)
        }
        _ => {
            let twice = b.add(count, count);
            emit_stream_absorb(b, tr, doubled, twice, StreamMutation::Honest)
        }
    }
}

/// Gate-B pricing (test only): rows by chip (a compression one `B3L` row, the harness's real-row
/// convention) of the carried absorb at capacity `cap` (its stream table, the periodic copy check
/// and the stream absorb over the doubled stream, `γ` drawn), or with `native = Some(c)` of the
/// native absorb it replaces (`2·c` extensions, both occurrences, then the draw), each after a
/// post-squeeze entry.
#[cfg(test)]
pub(crate) fn carried_absorb_rows_by_chip(
    cap: usize,
    native: Option<usize>,
) -> [usize; super::compiler::NUM_CHIPS] {
    use super::compiler::{NUM_CHIPS, chip_rows_of};
    let blocks = stream_blocks(2 * cap);
    let mut b = LfmBuilder::new()
        .with_wrap_hash(super::edsl::WrapHash::Blake3)
        .with_b3_lean(true);
    let arena = b.declare_arena((1 + 2 * cap + blocks) as u32);
    let count = b.hint_felt(arena, 0);
    let doubled: Vec<Ext> = (0..2 * cap)
        .map(|k| b.hint_word(arena, (1 + k) as u32).as_ext())
        .collect();
    let _full: Vec<Felt> = (0..blocks)
        .map(|k| b.hint_felt(arena, (1 + 2 * cap + k) as u32))
        .collect();
    let mut tr = WhirTranscript::for_builder(&mut b);
    let x = b.ext_const(&FEE::from(0xFEED_u64));
    tr.absorb_ext(&mut b, x);
    let _ = tr.sample_ext(&mut b);
    let from = b.instrs().len();
    match native {
        None => {
            let table = emit_stream_table(&mut b, &doubled);
            let _ = emit_carried_absorb(&mut b, &mut tr, &table, count, CarriedMutation::Honest);
        }
        Some(n) => {
            for v in doubled[..n].iter().chain(&doubled[..n]) {
                tr.absorb_ext(&mut b, *v);
            }
            let _ = tr.sample_ext(&mut b);
        }
    }
    let mut r = [0usize; NUM_CHIPS];
    for i in &b.instrs()[from..] {
        let (c, n) = chip_rows_of(i);
        r[c] += n;
    }
    r
}

/// The final block's live length `(32 + 24·count) mod 64` (64 for a multiple) by `count mod 8`,
/// and the number of full blocks before it beyond `3·(count >> 3)`.
const STREAM_FINAL_LEN: [usize; 8] = [32, 56, 16, 40, 64, 24, 48, 8];
const STREAM_FINAL_AT: [u64; 8] = [0, 0, 1, 1, 1, 2, 2, 3];

/// Blocks [`emit_stream_absorb`] chains for a stream of `nmax` extensions after the seed.
pub(crate) fn stream_blocks(nmax: usize) -> usize {
    (8 + 6 * nmax).div_ceil(16)
}

/// The final block `f` of a stream of `count` extensions after the seed (computed in the circuit
/// from the count's bits; there is no block unary since item 5).
pub(crate) fn stream_final_block(count: usize) -> usize {
    3 * (count / 8) + STREAM_FINAL_AT[count % 8] as usize
}

/// The default entry's column capacity `nmax` of a routed class's carried stream (D7: the
/// rectangle with the single F column cap; the staircase's tight per-position caps are entry
/// parameters). A verifier constant of the entry.
pub(crate) fn column_cap(class: char) -> Option<usize> {
    match class {
        'F' => Some(10_240),
        'W' => Some(340),
        // P holds 52 ordinary pages and nine private pages at eight columns each,
        // four columns per zero page, and 51 fixed-table columns.
        'P' => Some(
            crate::tables::page_w::cols::NUM_COLUMNS
                * (52 + crate::block_whir::slot_plan::PAGE_P_SLOTS)
                + crate::tables::page_w::zero_cols::NUM_COLUMNS
                    * crate::block_whir::slot_plan::PAGE_Z_SLOTS
                + 51,
        ),
        _ => None,
    }
}

/// Historical D7 staircase caps for the census probes (one cap per F position:
/// the tuple fixes the F count). DERIVED from the census on the 51 v0.3.1 statements under
/// KEY_VERSION 4's classes (a short walk group is W, so 190 F groups;
/// `wclass_probe::route2_wclass_probe`, which reproduces the version-3 table from the version-3
/// classes): per (F count, position) the maximum + 25 % (rounded up) where the cell holds 5 samples
/// or more (3 and 4 F groups), else the position's maximum over every F count + 25 %; past the
/// census's positions the default cap. The staircase entry's (`stair-replace`); the default entry
/// takes [`column_cap`]'s single 10,240.
#[cfg(test)]
pub(crate) fn tight_f_column_cap(n_f: usize, pos: usize) -> usize {
    const BY_POS: [usize; 9] = [7_169, 9_622, 7_365, 5_735, 2_588, 2_588, 13, 13, 1_944];
    match (n_f, pos) {
        (3, 0) => 5_690,
        (3, 1) => 9_622,
        (3, 2) => 5_903,
        (4, 0) => 4_007,
        (4, 1) => 7_133,
        (4, 2) => 7_365,
        (4, 3) => 5_735,
        _ => BY_POS.get(pos).copied().unwrap_or(10_240),
    }
}

/// PairSix's carried capacities, in the order of the six F groups.
pub(crate) const PAIR_SIX_F_CAPS: [usize; 6] = [4_096, 5_120, 5_120, 4_096, 5_120, 5_120];

/// D8 (lead, 2026-12-12): in the REPLACING mode the carried absorb replaces the native one only
/// where a group's column count or member order is data: F, W, P, and a K group short of its
/// class's five KECCAK_RND slots (the last K). A full K, C and E group (member order = slot order,
/// `C` a class constant) keeps the native absorb: a constant-length native absorb is already a
/// fixed program, and the carried one costs about 27.5 rows a capacity column against 17 native.
/// Returns a replaced group's carried capacity `nmax`, `None` for a group that keeps the native
/// absorb. `table_cols` are the group's tables' column counts in member order; `f_cap` the
/// entry's cap for this F position (the common F column cap).
///
/// The last K, selected by POSITION (`last_k`: the tuple's last K group, as `routed_groups`
/// selects its routed stream; review R-ROUTE2-LASTK M1, the lead's ruling): its count is
/// `r · w + w_lb` with `r` its KECCAK_RND members (`1 ≤ r ≤ 5`; the census has r = 5 in 12 of 51
/// statements, and r is not a catalog key) and `w`, `w_lb` the kinds' fixed widths, so the cap
/// is a full K's `5 · w + w_lb` = 7,407, from the slot plan's constants (one source). A K group
/// before the last (a full K) keeps the native absorb. `table_cols` is not read for K: the
/// caller's column check refuses a group past the cap.
pub(crate) fn replace_cap(
    class: char,
    last_k: bool,
    table_cols: &[usize],
    f_cap: usize,
) -> Option<usize> {
    let _ = table_cols;
    match class {
        'F' => Some(f_cap),
        'W' | 'P' => column_cap(class),
        'K' if last_k => {
            use crate::block_whir::slot_plan::{FULL, LOCAL_BYTES};
            let (_, rounds, _, width) = *FULL.iter().find(|f| f.0 == "KECCAK_RND")?;
            Some(rounds * width + LOCAL_BYTES.1)
        }
        _ => None,
    }
}

/// The replacing mode's admission at an entry's caps (prover and verifier derive it from the
/// admitted frame): per group its carried capacity ([`replace_cap`]), or `None` where the native
/// absorb is kept. PairSix uses its six rank-specific F caps. A group
/// whose columns exceed its capacity, or with a member wider than twice it (a slot read past the
/// doubled stream), is refused by name: such a statement is not this entry's.
#[cfg(test)]
pub(crate) fn carried_caps(
    classes: &[Option<char>],
    group_cols: &[Vec<usize>],
) -> Result<Vec<Option<usize>>, String> {
    carried_caps_at(classes, group_cols, super::route2_routing::R2Profile::Tight)
}

pub(crate) fn carried_caps_at(
    classes: &[Option<char>],
    group_cols: &[Vec<usize>],
    profile: super::route2_routing::R2Profile,
) -> Result<Vec<Option<usize>>, String> {
    let default_f_cap = column_cap('F').expect("the F cap");
    let n_f = classes.iter().filter(|c| **c == Some('F')).count();
    let pair_six = profile == super::route2_routing::R2Profile::PairSix;
    if pair_six && n_f != PAIR_SIX_F_CAPS.len() {
        return Err("route 2: the PairSix profile takes exactly six F ranks".into());
    }
    let last_k = crate::block_whir::slot_plan::last_k_of(classes);
    let mut f_rank = 0usize;
    let mut out = Vec::with_capacity(classes.len());
    for (g, (class, cols)) in classes.iter().zip(group_cols).enumerate() {
        let class = class.unwrap_or('?');
        let f_cap = if pair_six && class == 'F' {
            PAIR_SIX_F_CAPS[f_rank]
        } else {
            default_f_cap
        };
        let at = if class == 'F' {
            f_rank += 1;
            format!(" (F position {} of {n_f})", f_rank - 1)
        } else {
            String::new()
        };
        let nmax = replace_cap(class, Some(g) == last_k, cols, f_cap);
        if let Some(nmax) = nmax {
            let c: usize = cols.iter().sum();
            if c > nmax {
                return Err(format!(
                    "route 2 refuses the statement: group {g} class {class}{at} has {c} columns, \
                     over the entry's column cap {nmax}"
                ));
            }
            if let Some(w) = cols.iter().find(|&&w| w > 2 * nmax) {
                return Err(format!(
                    "route 2 refuses the statement: group {g} class {class}{at} has a member of \
                     width {w}, over twice the entry's column cap {nmax}"
                ));
            }
        }
        out.push(nmax);
    }
    Ok(out)
}

/// ★ Piece 10, first slice (B7a mode, `ZF_R2_LEAF`, a routed group of the real leaf): the carried
/// opening's entry on the group's column stream, from `entry`, the fork exactly as phase C's last
/// constraint round left it (`TableWalk::entry`: the actual same-fork output, not a 32-byte
/// stand-in). `values` are the walk's column values in member order (the cells phase C's
/// residual and the native stacked verifier read); the second occurrence is `C` arena cells the
/// packer writes (`route2_open::push_second_occurrence`), held to the first by the periodic copy
/// check of [`emit_carried_absorb`] over ONE [`StreamTable`] at the entry's capacity `nmax` (the
/// class's [`column_cap`]: the doubled stream is the `C` walk cells then `2·nmax − C` arena cells,
/// the periodic extension to `C + nmax` and canonical zeros past it). The count is a program
/// constant of the plan here (the tuple program's comes from the presence cells, with its own
/// negative: review R-ROUTE2-ADMISSION condition 7). Returns `γ`, the stream table and the
/// outgoing transcript; the differential asserts `γ` equal to the native opening's on the same
/// proof, the replacing mode runs the native chains on the outgoing transcript.
pub(crate) fn emit_carried_entry_in_leaf(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    entry: WhirTranscript,
    values: &[Ext],
    nmax: usize,
    mutation: CarriedMutation,
) -> Result<(Ext, StreamTable, WhirTranscript), String> {
    let table = hint_carried_stream(b, arena, at, values, nmax)?;
    let count = b.felt_const(FE::from(values.len() as u64));
    let (gamma, out) = emit_carried_entry_on(b, entry, &table, count, mutation);
    Ok((gamma, table, out))
}

/// [`emit_carried_entry_in_leaf`]'s stream half: the doubled stream (the `C` walk cells, then
/// `2·nmax − C` arena cells) and its ONE table, built before phase C so phase C's typed bodies
/// read their factor values from the table the carried absorb then hashes (review R-ROUTE2-8C-R2
/// piece 10: one stream producer). Hints the same arena cells, in the same place, as the entry.
pub(crate) fn hint_carried_stream(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    values: &[Ext],
    nmax: usize,
) -> Result<StreamTable, String> {
    let c = values.len();
    if !(2..=nmax).contains(&c) {
        return Err(format!(
            "route 2: a carried stream of {c} columns at capacity {nmax}"
        ));
    }
    let mut doubled = values.to_vec();
    for _ in c..2 * nmax {
        doubled.push(b.hint_word(arena, *at).as_ext());
        *at += 1;
    }
    Ok(emit_stream_table(b, &doubled))
}

/// Lane r2e2e-25 (the leaf tail): [`hint_carried_stream`] from cells already hinted in ONE block
/// with the factor values (`tail`, [`super::whir_batch::hint_batched_after_g_stream`]): the same
/// `C`-range refusal, the stream the values followed by the tail (`2·nmax` cells).
pub(crate) fn carried_stream_from(
    b: &mut LfmBuilder,
    values: &[Ext],
    tail: &[Ext],
    nmax: usize,
) -> Result<StreamTable, String> {
    let c = values.len();
    if !(2..=nmax).contains(&c) || c + tail.len() != 2 * nmax {
        return Err(format!(
            "route 2: a carried stream of {c} columns and {} tail cells at capacity {nmax}",
            tail.len()
        ));
    }
    let mut doubled = values.to_vec();
    doubled.extend_from_slice(tail);
    Ok(emit_stream_table(b, &doubled))
}

/// [`emit_carried_entry_in_leaf`]'s absorb half on a built stream: `count` the stream's column
/// count (a plan constant, or the partition walk's count over the slots' presence cells).
pub(crate) fn emit_carried_entry_on(
    b: &mut LfmBuilder,
    mut entry: WhirTranscript,
    table: &StreamTable,
    count: Felt,
    mutation: CarriedMutation,
) -> (Ext, WhirTranscript) {
    let gamma = emit_carried_absorb(b, &mut entry, table, count, mutation);
    (gamma, entry)
}

/// Review R-ROUTE2-8C-R2 piece 10 / R-ROUTE2-ADMISSION condition 8: the checkpoints beyond `γ`,
/// from a transcript right after its `γ` draw: the next draw (`γ′` where the group has commit-time
/// answers) and, after appending it, the draw after that (an actual next append). The route-2
/// differential runs this on the carried transcript and on the native one and asserts both pairs
/// equal: an equal `γ` fixes the segment's bytes, these read the squeeze cursor and the chaining
/// state every later draw comes from. Equal to the host transcript's (`carried_tests`).
pub(crate) fn emit_checkpoints_beyond_gamma(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
) -> [Ext; 2] {
    let gamma_p = tr.sample_ext(b);
    tr.absorb_ext(b, gamma_p);
    [gamma_p, tr.sample_ext(b)]
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): EVERY `ZF_R2_FAULT`
/// word any reader acts on, the packer's cell arms and the program arms. Every reader takes the
/// word through [`r2_fault_word`], which refuses a word off this list, so no arm can be accepted by
/// one reader and refused by another (three card arms were lost to two lists).
#[cfg(feature = "r2-fault")]
pub(crate) const R2_FAULT_WORDS: &[&str] = &[
    // Design B change U (tierkey lane): the verifier expects level 1's identity with one bit
    // flipped in the final proof's published words (an honest proof must then be refused: the
    // identity cells are part of the verified statement).
    "tier-id-flip",
    // Design B change U on two cards (u2card lane): the range verifier expects leaf 0's identity,
    // or the join's, with one bit flipped in the final proof's published words (an honest range
    // proof must then be refused: those identity cells are part of the verified statement).
    "range-leaf-id-flip",
    "range-join-id-flip",
    // Design B change U on two cards (u2cov lane): the PROVER pads the range join to the LARGEST
    // covering entry of the range tier file, not the least (the verifier, deriving the least, must
    // refuse the proof: the padded tier is the block's, not the prover's pick).
    "range-join-pad-larger",
    // Design W: the PROVER pads a range leaf to the LARGEST covering entry of the W list, not the
    // least (the verifier, deriving the least, must refuse the proof).
    "range-leaf-pad-larger",
    // D13 piece 4 (lane r2e2e-26): the `-chain` front's sponge reads a SECOND hinted seed (25 arena
    // words after the descriptor), not descriptor v5's hashed FRONT cells. `front-shadow-seed`: the
    // shadow is the honest seed with cv[0] + 1 (the bound digest unchanged; must FAIL at level 1:
    // z moved, the differential's z assert or the replacing mode's first check); its twin
    // `front-shadow-seed-same`: the shadow equals the honest seed (must PROVE: the extra words and
    // hints are not what fails).
    "front-shadow-seed",
    "front-shadow-seed-same",
    // The CURSOR reviewer's arm (piece 4): the FRONT record's cv[0] + 1 AND the digest rebuilt over
    // it (the bind passes): must FAIL at level 1 (the differential's z assert; the replacing mode's
    // base-proof checks).
    "front-seed-rehash",
    // D13 piece 5 (the tail from v5's cells), in the prover's words, the digest unchanged: the
    // OUTPUT record's byte 0 plus one (`-commitconst`: the COMMIT target from the constants), the
    // ID record's limbs 0 and 1 swapped. Under `-commitconst` and `id-limb-swap` the prover also
    // writes its tight file over ITS OWN public words (a cheating prover's file; the honest encoder
    // refuses words that are not the derived ones). D13 piece 6: `verify-desc-zero`, the verifier
    // expecting zero descriptor words (an honest proof must be refused).
    "out-byte-bump",
    "out-byte-bump-commitconst",
    "id-limb-swap",
    "verify-desc-zero",
    // M4 (lane r2e2e-25): the first PRESENT PAGE_Z / PAGE_P slot's OFFSET leg value plus one (must
    // FAIL at level 1); its twin drops the legs' value asserts (must PROVE: the barrier). The
    // first PAGE_W slot's pinned aux plus one (must FAIL); its twin drops the aux pin (PROVES).
    "m4-ramp-bump",
    "m4-ramp-bump-noassert",
    "m4-pagew-aux-bump",
    "m4-pagew-aux-bump-nopin",
    // M4 (lane r2e2e-25, review R-ROUTE2-LEGS): the first PRESENT CPU slot's TIMESTAMP leg value
    // plus one in each typed group (must FAIL); its twin drops the value asserts (PROVES).
    "m4-ts-bump",
    "m4-ts-bump-noassert",
    // SHARES H2 (lane r2e2e-25): the opening's members are the slot list; the first ABSENT slot
    // claimed present there (must FAIL at level 1: the share's width check `a = present·W`).
    "h2-absent-present",
    // LEGS M2's C item (lane r2e2e-25): the prepared gather by slot reads the first prepared table
    // one column on (must FAIL at level 1: the prepared opening).
    "prep-slot-ord-bump",
    // Lane r2e2e-25 (the leaf tail's group side): the last routed position's bus fraction set to
    // (1, 1) (must FAIL: the bus closure).
    "pos-frac-last-one",
    // Review R-ROUTE2-ROUNDS M1 / L2 (lane r2e2e-25): a live round's padding value set to 1 (must
    // FAIL: the bounded absorb's zero tail); junk in a dead slot's block-1 value (must PROVE); a
    // present slot claimed absent in the opening (must FAIL); a live position read at the next id in
    // the fractions only (must FAIL).
    "rounds-pad-nonzero",
    "rounds-dead-junk",
    "h2-present-absent",
    "pos-frac-live-move",
    // Piece A.2a (lane r2e2e-21): an ABSENT slot's rank word set to 1 (the rank binding must refuse);
    // its twin with the rank asserts dropped (must prove: the absent term is gated by presence).
    "slot-absent-rank",
    "slot-absent-rank-noassert",
    // D12.1 (lane r2e2e-21): an ABSENT local unit's bin and position read the first unit's presence
    // (the local stream must refuse at the equality to native); its twin drops those asserts.
    "local-presence-swap",
    "local-presence-swap-noassert",
    // D12.1: unit 0's output p plus one in the data-shape copy only (the equality to native must
    // refuse; its twin drops those asserts and must prove: nothing else reads the copy in the
    // differential).
    "local-output-bump",
    "local-output-bump-noassert",
    // D12.1: the first local member's data-shape claim p plus one after the stream (only the
    // equality to native can refuse).
    "local-claim-bump",
    "local-claim-bump-noassert",
    // D12.2 (lane r2e2e-22): the first local group's first member whose kind has two admitted
    // heights selects the next height's digest (the differential's (z_g, alpha_g) equality must
    // refuse; its twin drops that equality and must prove; the replacing mode must refuse).
    "local-digest-height",
    "local-digest-height-noassert",
    // D12.3a (lane r2e2e-22): the replacing mode's first ABSENT local unit's hinted output p is one
    // (the canonical-zero assert must refuse; -noassert drops it: the local balance must refuse;
    // -nobalance drops both and must prove: nothing else reads an absent unit's output).
    "local-absent-output",
    "local-absent-output-noassert",
    "local-absent-output-nobalance",
    // D12.3b (lane r2e2e-22): the replacing mode's conditional local-state absorb with any_local
    // replaced by one (a group with no local table absorbs its speculative state) or by zero (a
    // local group drops its state): each moves the fork's transcript off the native one.
    "local-absorb-always",
    "local-absorb-never",
    // D12.3b part 1's (c) twins (lane r2e2e-23): the same replacement applied ONLY where it equals
    // the honest any_local (always on a local group, never on a group with no local table): must
    // prove (the failures above are the branch flip, not the mechanism).
    "local-absorb-always-noop",
    "local-absorb-never-noop",
    // D12.3b part 2 (lane r2e2e-23): phase C's stride mux with any_local replaced by one (stride
    // five on a group with no local table) / zero (stride three on a local group): each must be
    // refused; the -noop twins apply it only where it equals the honest value and must prove.
    "phasec-stride-five",
    "phasec-stride-five-noop",
    "phasec-stride-three",
    "phasec-stride-three-noop",
    // D12.3b condition 4 (lane r2e2e-23): the first local F group's LOCAL_BYTES slot moved from
    // present to absent in the prover's descriptor words (presence, height, offset, aux and the
    // unary bits zeroed: B1's own asserts hold; the digest unchanged): the bind must refuse;
    // -nobind drops the bind (the structural any_local = KECCAK_RND_0 assert must refuse);
    // -nostruct drops the bind and the structural asserts (informative: what refuses next).
    "local-presence-move",
    "local-presence-move-nobind",
    "local-presence-move-nostruct",
    // D10 REGISTER (lane r2e2e-23): REGISTER's final_pc_ts cell plus 4 (the canonical body's bus
    // fingerprint moves): level 1 must refuse.
    "d10-fpts-bump",
    // D10 PAGE_* (lane r2e2e-23): the first two page members of one kind in a group exchange their
    // base cells (phase C's rebuilt = residual must refuse); -noassert drops that assert and must
    // prove (nothing else reads a page term's extras).
    "d10-page-swap",
    "d10-page-swap-noassert",
    // Review R-ROUTE2-LOCALARGUE L1 (lane r2e2e-23): the replacing mode's first local member's
    // stream claim p plus one before phase C reads it: level 1 must refuse.
    "local-stream-claim-bump",
    // D12.4 (lane r2e2e-23): units 0 and 1's by-position local pairs exchanged before phase C
    // (a group with a local table): level 1 must refuse.
    "local-pos-swap",
    "local-split-off-by-one",
    "local-split-off-by-one-noassert",
    "local-rows-mask-short",
    "local-rows-mask-short-noassert",
    "local-rows-mask-long",
    "local-absent-claim-nonzero",
    // Review R-ROUTE2-D10B L1 (lane r2e2e-23): base_hi without the sign term (must refuse on the
    // stack page); base_hi plus one with base_lo kept; d10-fpts-bump with phase C's rebuilt =
    // residual dropped (must prove: that assert is the barrier).
    "d10-page-nosign",
    "d10-page-hi-bump",
    "d10-fpts-bump-noassert",
    "none",
    "dead",
    "periodic",
    "swap",
    "last",
    "single",
    "single-noassert",
    "prepared-fresh",
    "cursor",
    "cursor-gammaonly",
    "share-ordinal",
    "chain-word",
    "chain-dead",
    "only-claim",
    "only-gp",
    "only-weight",
    "only-final",
    "only-next",
    "site-r0-last",
    "site-r1-sibling",
    "site-opt-root",
    "site-final-value",
    "site-tail",
    "site-final-nonce",
    "phasec-fullwidth",
    "phasec-deadadvance",
    "phasec-bump",
    "phasec-bump-noassert",
    "phasec-slot-claimswap",
    "phasec-slot-claimswap-noassert",
    "desc-open",
    "desc-open-noassert",
    "desc-height",
    "desc-height-noassert",
    "phasec-rank-swap",
    "phasec-rank-swap-noassert",
    "phasec-rank-swap-norebuilt",
    "phasec-rank-swap-bare",
    "desc-open-t",
    "desc-open-t-noassert",
    "closing-opt-ungated",
    "closing-tail-ungated",
    "closing-rows-ungated",
    "phasec-walk-swap",
    "routed-slot-move",
    "routed-slot-move-noassert",
    "routed-slot-move-notie",
    "routed-present-flip",
    "routed-present-flip-noassert",
    "routed-present-flip-notie",
    "desc-open-t-noentry",
    "desc-open-t-entryonly",
    "desc-open-t-none",
    "closing-eq-ungated",
    "phasec-walk-swap-notierank",
    "phasec-walk-swap-partonly",
    "phasec-walk-swap-rebuiltonly",
    "phasec-walk-swap-bare",
    "d10-ts-swap",
    "routed-present-flip-nochunk",
    "routed-present-flip-nochunknotie",
    "routed-local-slot-move",
    "routed-local-slot-move-noassert",
    "routed-local-slot-move-notie",
    "routed-local-present-flip-nochunk",
    "routed-local-present-flip-nochunknotie",
    "phasec-fullwidth-p",
    "phasec-fullwidth-p-norebuilt",
    "routed-page-slot-move",
    "routed-page-slot-move-noassert",
    "routed-page-slot-move-notie",
    "routed-local-f-slot-move",
    "routed-local-f-slot-move-notie",
    "desc-open-t-nofront",
    "chain-env-dead-a-index",
    "chain-env-dead-a-index-noassert",
    "chain-env-dead-a-tail",
    "chain-env-dead-a-tail-noassert",
    "chain-env-dead-b",
    // Lane r2e2e-28 (D14's card gate): the F ladder capacity 13 on both sides (`route2_counts::cap_of`):
    // 26427147's 14-step F bin is then not governed (straight ladders, today's leaf).
    "gov-fcap-13",
];

/// The `ZF_R2_FAULT` word, `None` when unset; a word off [`R2_FAULT_WORDS`] panics (in every reader
/// alike).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_word() -> Option<String> {
    let w = std::env::var("ZF_R2_FAULT").ok()?;
    assert!(
        R2_FAULT_WORDS.contains(&w.as_str()),
        "ZF_R2_FAULT={w}: not one of {R2_FAULT_WORDS:?}"
    );
    Some(w)
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): the checkpoint
/// arms of `ZF_R2_FAULT` for the differential's checkpoints beyond `γ`: `cursor` = one extra draw
/// on the carried transcript after `γ` (`γ` unchanged, the squeeze cursor moved: level 1 must
/// fail at the checkpoints), `cursor-gammaonly` = the same with only `γ` asserted (its twin: level
/// 1 must then EXECUTE, so the checkpoints are what refuse `cursor`). Returns (skew, assert the
/// checkpoints).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_checkpoint() -> (bool, bool) {
    match r2_fault_word().as_deref() {
        Some("cursor") => (true, true),
        Some("cursor-gammaonly") => (true, false),
        _ => (false, true),
    }
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): the bounded
/// chain's data-shape closing arm of `ZF_R2_FAULT`: `share-ordinal` = every member share of a
/// `-chain` group weighs its columns from `γ^0` ([`ShareMutation::OrdinalZero`]: claim and weight
/// both moved): level 1 must fail at the chain's final check.
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_share() -> ShareMutation {
    match r2_fault_word().as_deref() {
        Some("share-ordinal") => ShareMutation::OrdinalZero,
        _ => ShareMutation::Honest,
    }
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): item 3's descriptor
/// arms. `desc-open`: the prover's descriptor arena carries the first variable group's opening
/// `h` moved to another in-envelope height (the digest the leaf binds stays the true one);
/// `desc-open-noassert`: the same with the digest bind dropped (the chain alone must refuse).
/// Returns (move the opening, drop the bind).
/// `desc-height[-noassert]` (item 3 (b)): the first present F slot's B1 height (its record word
/// and unary bits) moved up by one in the prover's words: phase C, nv and the opening share all
/// read that ONE copy. Returns (move the opening, move a height, drop the bind).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_desc() -> (bool, bool, bool) {
    match r2_fault_word().as_deref() {
        Some("desc-open") => (true, false, false),
        Some("desc-open-noassert") => (true, false, true),
        Some("desc-height") => (false, true, false),
        Some("desc-height-noassert") => (false, true, true),
        Some(
            "desc-open-t-noassert"
            | "desc-open-t-noentry"
            | "desc-open-t-entryonly"
            | "desc-open-t-none"
            | "desc-open-t-nofront"
            | "routed-slot-move-noassert"
            | "routed-slot-move-notie"
            | "routed-present-flip-noassert"
            | "routed-present-flip-notie"
            | "routed-present-flip-nochunk"
            | "routed-present-flip-nochunknotie"
            | "routed-local-slot-move-noassert"
            | "routed-local-slot-move-notie"
            | "routed-local-present-flip-nochunk"
            | "routed-local-present-flip-nochunknotie"
            | "routed-page-slot-move-noassert"
            | "routed-page-slot-move-notie"
            | "routed-local-f-slot-move-notie"
            | "local-presence-move-nobind"
            | "local-presence-move-nostruct",
        ) => (false, false, true),
        _ => (false, false, false),
    }
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): D12.3b condition 4's
/// arms `local-presence-move[-nobind|-nostruct]`. Returns (move the slot, drop the structural
/// asserts).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_local_presence() -> (bool, bool) {
    match r2_fault_word().as_deref() {
        Some("local-presence-move" | "local-presence-move-nobind") => (true, false),
        Some("local-presence-move-nostruct") => (true, true),
        _ => (false, false),
    }
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): review
/// R-ROUTE2-DESC-LEAF M1's descriptor arms: `Some(false)` moves a routed member's slot word,
/// `Some(true)` marks a table-less unit present (see `Route2Leaf::with_descriptor`); the
/// `routed-local-*` words (LOCALC M2) apply in the first LOCAL routed group
/// ([`r2_fault_routed_local`]).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_routed() -> Option<bool> {
    match r2_fault_word().as_deref() {
        Some(
            "routed-slot-move"
            | "routed-slot-move-noassert"
            | "routed-slot-move-notie"
            | "routed-local-slot-move"
            | "routed-local-slot-move-noassert"
            | "routed-local-slot-move-notie"
            | "routed-page-slot-move"
            | "routed-page-slot-move-noassert"
            | "routed-page-slot-move-notie"
            | "routed-local-f-slot-move"
            | "routed-local-f-slot-move-notie",
        ) => Some(false),
        Some("routed-local-present-flip-nochunk" | "routed-local-present-flip-nochunknotie") => {
            Some(true)
        }
        Some(
            "routed-present-flip"
            | "routed-present-flip-noassert"
            | "routed-present-flip-notie"
            | "routed-present-flip-nochunk"
            | "routed-present-flip-nochunknotie",
        ) => Some(true),
        _ => None,
    }
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): whether the routed
/// arm applies in a LOCAL group (LOCALC M2's tie) rather than a non-local one.
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_routed_local() -> bool {
    r2_fault_word().is_some_and(|w| w.starts_with("routed-local-"))
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the routed arm's
/// class when it is aimed at one (`routed-page-*`: the P group, review R-ROUTE2-PAGE's real-data
/// negative; `routed-local-f-*`: a local F group), else any routed group of the arm's locality.
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_routed_class() -> Option<char> {
    let w = r2_fault_word()?;
    if w.starts_with("routed-page-") {
        Some('P')
    } else if w.starts_with("routed-local-f-") {
        // Review R-ROUTE2-LASTK L4: one local slot-move arm stays on a local F group (the
        // `routed-local-*` words now land in the last K, the first local routed group).
        Some('F')
    } else {
        None
    }
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): review
/// R-ROUTE2-DESC-LEAF H1's card arm: `desc-open-t[-noassert]` moves ONLY the first variable
/// group's opening `t` (to another value of its envelope; `h` kept) in the prover's descriptor
/// words, the digest the leaf binds kept (`-noassert`: the bind dropped, so the commit-OOD entry,
/// round 0's `[t > p]` and the closing alone must refuse).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_desc_t() -> bool {
    matches!(
        r2_fault_word().as_deref(),
        Some(
            "desc-open-t"
                | "desc-open-t-noassert"
                | "desc-open-t-noentry"
                | "desc-open-t-entryonly"
                | "desc-open-t-none"
                | "desc-open-t-nofront"
        )
    )
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): which consumers of
/// a bounded group's opening cells read the layout's `(h, t)` as constants instead (the t-only
/// arm's factorial): `(entry, chain and closing)`.
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_t_consumers() -> (bool, bool) {
    match r2_fault_word().as_deref() {
        Some("desc-open-t-noentry") => (true, false),
        Some("desc-open-t-entryonly") => (false, true),
        Some("desc-open-t-none" | "desc-open-t-nofront") => (true, true),
        _ => (false, false),
    }
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the front at data
/// shape's twin of the t-only arm: `desc-open-t-nofront` = every consumer (the entry and the local
/// continuation, the chain and the closing, AND the front's answer absorb) reads the layout's
/// `(h, t)` as constants, so no consumer reads the moved `t`: every level must PROVE. The host's
/// words check then refuses the file ("tight proof does not publish the derived words in order":
/// the published descriptor words carry the moved `t`), an extra layer outside the levels; the
/// twin's pass is "every level proves", not the cli's exit status. `desc-open-t-none` leaves the
/// front reading it (must FAIL at level 1 once the front is at data shape).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_t_front_constant() -> bool {
    matches!(r2_fault_word().as_deref(), Some("desc-open-t-nofront"))
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): D13 piece 4's shadow
/// seed: `Some(bump)` under `front-shadow-seed` (`true`: cv[0] + 1) or `front-shadow-seed-same`
/// (`false`: the honest values).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_front_shadow() -> Option<bool> {
    match r2_fault_word().as_deref() {
        Some("front-shadow-seed") => Some(true),
        Some("front-shadow-seed-same") => Some(false),
        _ => None,
    }
}

/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the closing's
/// data-row arms ([`DataRowMutation`]) on every bounded group.
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_data_row() -> DataRowMutation {
    match r2_fault_word().as_deref() {
        Some("closing-opt-ungated") => DataRowMutation::OptionalUngated,
        Some("closing-tail-ungated") => DataRowMutation::TailUngated,
        Some("closing-rows-ungated") => DataRowMutation::RowsUngated,
        Some("closing-eq-ungated") => DataRowMutation::EqUngated,
        _ => DataRowMutation::Honest,
    }
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): the bisect arms
/// of the `-chain` differential: `ZF_R2_FAULT=only-claim | only-gp | only-weight | only-final |
/// only-next` asserts that one of its five pairs alone.
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_only_pair() -> Option<usize> {
    match r2_fault_word().as_deref() {
        Some("only-claim") => Some(0),
        Some("only-gp") => Some(1),
        Some("only-weight") => Some(2),
        Some("only-final") => Some(3),
        Some("only-next") => Some(4),
        _ => None,
    }
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): the phase-C
/// differential's arms: `ZF_R2_FAULT=phasec-fullwidth`: the counted rounds absorb `D_cap` values a
/// live slot whatever the degree ([`super::route2_phase_c::RoundsMutation::FullWidth`]; VACUOUS on a
/// group of degree 4 = `D_cap`, which 25475471's one differential group is: card 16:29Z);
/// `phasec-deadadvance`: a dead round slot's transcript state kept
/// ([`super::route2_phase_c::RoundsMutation::DeadRoundAdvances`]; every group has dead slots past
/// its rounds below K = 27), level 1 must fail at the differential's draw.
/// `phasec-fullwidth-p` (review R-ROUTE2-PHASEC-LEAF L4 with D11's routed P): the same full-width
/// absorb in the P group only (degree 2, so the arm is not vacuous there); every other group honest;
/// in both the differential and the replacing mode (R-ROUTE2-PAGE L1). `phasec-fullwidth-p-norebuilt`:
/// the same with the `rebuilt = residual` assert dropped (its factorial twin).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_phase_c_in(class: char) -> super::route2_phase_c::RoundsMutation {
    match r2_fault_word().as_deref() {
        Some(w @ ("phasec-fullwidth-p" | "phasec-fullwidth-p-norebuilt")) if class == 'P' => {
            eprintln!("R2FAULT {w}: the P group absorbs D_cap values a live round");
            super::route2_phase_c::RoundsMutation::FullWidth
        }
        Some("phasec-fullwidth-p" | "phasec-fullwidth-p-norebuilt") => {
            super::route2_phase_c::RoundsMutation::Honest
        }
        _ => r2_fault_phase_c(),
    }
}

#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_phase_c() -> super::route2_phase_c::RoundsMutation {
    match r2_fault_word().as_deref() {
        Some("phasec-fullwidth") => super::route2_phase_c::RoundsMutation::FullWidth,
        Some("phasec-deadadvance") => super::route2_phase_c::RoundsMutation::DeadRoundAdvances,
        _ => super::route2_phase_c::RoundsMutation::Honest,
    }
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): review
/// R-ROUTE2-PHASEC-LEAF item 4: `phasec-bump` = the data-shape rebuilt sum plus one with the
/// transcript intact (level 1 must fail at phase C's `rebuilt = residual`); `phasec-bump-noassert` =
/// the same with that assert dropped (its twin: level 1 must then EXECUTE, so that assert is what
/// refuses the bump).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_rebuilt() -> super::route2_phase_c::RebuiltFault {
    match r2_fault_word().as_deref() {
        Some("phasec-bump") => super::route2_phase_c::RebuiltFault::Bump,
        Some("phasec-bump-noassert") => super::route2_phase_c::RebuiltFault::BumpNoAssert,
        Some("phasec-slot-claimswap") => super::route2_phase_c::RebuiltFault::ClaimSwap,
        Some("phasec-slot-claimswap-noassert") => {
            super::route2_phase_c::RebuiltFault::ClaimSwapNoAssert
        }
        // Item 3 (c)'s factorial: the rebuilt sum's assert dropped (no bump).
        Some(
            "phasec-rank-swap-norebuilt"
            | "phasec-fullwidth-p-norebuilt"
            | "phasec-rank-swap-bare"
            | "phasec-walk-swap-partonly"
            | "phasec-walk-swap-bare"
            | "d10-page-swap-noassert"
            | "d10-fpts-bump-noassert"
            | "local-split-off-by-one-noassert"
            | "local-rows-mask-short-noassert",
        ) => super::route2_phase_c::RebuiltFault::NoAssert,
        _ => super::route2_phase_c::RebuiltFault::Honest,
    }
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): with
/// TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): with
/// `ZF_R2_FAULT_GROUP=<g>`, the group-selecting arms (`h2-*`, `slot-absent-rank*`,
/// `phasec-rank-swap*`, `desc-open*`, `desc-open-t*`) act on group `g` only (KEY_VERSION 4's W
/// twins: a short walk group is no longer the first F group the arms used to reach).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_target(g: usize) -> bool {
    std::env::var("ZF_R2_FAULT_GROUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .is_none_or(|x| x == g)
}

/// `ZF_R2_ONLYGROUP=<g>`, only group g takes the bounded chain (every other group native).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_only_group(g: usize) -> bool {
    std::env::var("ZF_R2_ONLYGROUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .is_none_or(|x| x == g)
}

/// Review R-ROUTE2-CHAIN M2: word offsets of named live cells in one run's round words (the order
/// [`super::whir_chain::RoundStorage::hint`] reads, mirrored from
/// [`super::whir_chain::round_words`]'s terms; each round's walk is asserted equal to its word
/// count): the LAST round-0 query's first value, round 1's query 57's (or its last query's) first
/// sibling word, the optional round's successor root (only where the final round is 3), the final
/// round's first sent value, the tail's first message word and the final query nonce.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChainSites {
    pub r0_last_value: usize,
    pub r1_sibling: usize,
    pub optional_root: Option<usize>,
    pub final_value: usize,
    pub tail_message: Option<usize>,
    pub final_nonce: usize,
}

pub(crate) fn chain_sites(shape: &super::whir_chain::ChainShape) -> ChainSites {
    let dw = shape.digest_words;
    let rf = (0..shape.rounds())
        .find(|&r| shape.final_vars_at(r).is_some())
        .expect("a final round");
    let mut out = ChainSites::default();
    let mut at = 0usize;
    for r in 0..shape.rounds() {
        let start = at;
        if r == rf + 1 {
            out.tail_message = Some(at);
        }
        at += 2 * shape.messages(r);
        let [f, o, q] = shape.carries(r);
        if r == rf {
            assert!(q, "the final round carries its query nonce");
            out.final_nonce = at + usize::from(f) + usize::from(o);
        }
        at += usize::from(f) + usize::from(o) + usize::from(q);
        if shape.owns_current(r) {
            at += dw * shape.trees_at(r) * shape.cap_words(shape.current_depth(r), shape.caps[r]);
        }
        let block = shape.current_block(r);
        let path = dw * shape.current_path(r);
        if shape.queried(r) {
            let n = shape.queries(r) * shape.trees_at(r);
            if r == 0 {
                out.r0_last_value = at + (n - 1) * (block + path);
            }
            if r == 1 {
                let k = 57.min(n - 1);
                out.r1_sibling = at + k * (block + path) + block;
            }
            at += n * (block + path);
        }
        if shape.next_depth(r).is_some() {
            if r == 2 && rf == 3 {
                out.optional_root = Some(at);
            }
            at += dw + 1;
        }
        if let Some(rem) = shape.final_vars_at(r) {
            out.final_value = at;
            at += 1 << rem;
        }
        assert_eq!(
            at - start,
            super::whir_chain::round_words(shape, r) as usize,
            "round {r}: the sites' walk and the word count"
        );
    }
    out
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): the packer arms
/// of `ZF_R2_FAULT` on the FIRST F group's chain words (`words`: that group's chains as
/// `push_chains` wrote them, the run's final value first): `chain-word` = round 0's first
/// sumcheck coefficient changed (a live word of the bounded chain: level 1 must fail);
/// `chain-dead` = the run's native final-value word changed (under `stair-replace-chain` no
/// instruction reads it: the proof must verify; under `rect-chain` the differential asserts it).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_chain(
    words: &mut [super::word::LfmWord],
    shape: &super::whir_chain::ChainShape,
) {
    let junk = super::word::ext_word(&FEE::new([
        FE::from(0xC4A1u64),
        FE::from(7u64),
        FE::from(9u64),
    ]));
    // Rounds start after the run's final value (word 0). A changed word keeps its kind: a felt's
    // lane 0 moved by one (a value, a nonce), a digest word's lane 0 flipped below 2^32.
    let sites = chain_sites(shape);
    let bump = |w: &mut super::word::LfmWord| w[0] += FE::one();
    let flip = |w: &mut super::word::LfmWord| {
        use math::field::traits::IsPrimeField;
        let x = crate::tables::types::GoldilocksField::canonical(w[0].value()) ^ 1;
        w[0] = FE::from(x);
    };
    let at = |k: usize| 1 + k;
    match r2_fault_word().as_deref() {
        Some("chain-word") => words[1] = junk,
        Some("chain-dead") => words[0] = junk,
        Some("site-r0-last") => bump(&mut words[at(sites.r0_last_value)]),
        Some("site-r1-sibling") => flip(&mut words[at(sites.r1_sibling)]),
        Some("site-opt-root") => {
            if let Some(k) = sites.optional_root {
                flip(&mut words[at(k)]);
            }
        }
        Some("site-final-value") => bump(&mut words[at(sites.final_value)]),
        Some("site-tail") => {
            if let Some(k) = sites.tail_message {
                bump(&mut words[at(k)]);
            }
        }
        Some("site-final-nonce") => bump(&mut words[at(sites.final_nonce)]),
        _ => {}
    }
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR): the program-side
/// arms of `ZF_R2_FAULT` for the in-leaf carried entry (review L1): `single` = the carried absorb
/// hashes ONE occurrence (`CarriedMutation::SingleCopy`: the periodic-copy check kept, the message
/// changed), `single-noassert` = the same with the gamma assertion skipped (its twin: level 1 must
/// then EXECUTE, so the gamma assertion is what refuses `single`). Returns (mutation, assert).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_program() -> (CarriedMutation, bool) {
    match r2_fault_word().as_deref() {
        Some("single") => (CarriedMutation::SingleCopy, true),
        Some("single-noassert") => (CarriedMutation::SingleCopy, false),
        _ => (CarriedMutation::Honest, true),
    }
}

/// The test fault's prepared arm (feature `r2-fault`; MUST NOT EXIST IN ANY PR): with
/// `ZF_R2_FAULT=prepared-fresh`, a replaced group's prepared opening runs on a FRESH fork (the
/// phase-C tap, before the carried absorb) instead of the carried chain's outgoing fork: review
/// R-ROUTE2-ADMISSION condition 6's real-data PreparedFreshFork (level 1 must fail: the prepared
/// opening's checks under other challenges have no execution).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_prepared_fresh() -> bool {
    r2_fault_word().as_deref() == Some("prepared-fresh")
}

/// ★ Piece 9 / 10 (B7a mode, the page group of the real leaf): the prepared append on `fork`,
/// the fork the carried opening's chain left (the outgoing carried fork, fed straight in: a
/// post-squeeze state), its values gathered by [`emit_prepared_gather`] from the SAME stream
/// table the carried entry hashed: DECODE at ordinal 0, each prepared page at its member's
/// ordinal (`decode` / `pages`: `(column ordinal, prefix)` in prepared layout order, per-block
/// constants here, the descriptor's cells in the tuple program). Returns the prepared `γ` (no
/// `γ′`: the prepared roots carry no answers); the caller asserts it equal to the native
/// prepared opening's `γ`.
pub(crate) fn emit_prepared_append_in_leaf(
    b: &mut LfmBuilder,
    mut fork: WhirTranscript,
    table: &StreamTable,
    decode: (usize, usize),
    pages: &[(usize, usize)],
) -> Result<Ext, String> {
    let page_prefix = pages.first().map_or(0, |p| p.1);
    if decode.0 != 0 || pages.iter().any(|p| p.1 != page_prefix) {
        return Err(format!(
            "route 2: a prepared stack not at DECODE's ordinal 0 or of two page prefixes ({decode:?}, {pages:?})"
        ));
    }
    let one = b.felt_const(FE::one());
    let cell = |b: &mut LfmBuilder, ord: usize| MemberOpenCells {
        present: one,
        ord0: b.felt_const(FE::from(ord as u64)),
        pieces: Vec::new(),
    };
    let decode_cells = cell(b, decode.0);
    let page_cells: Vec<MemberOpenCells> = pages.iter().map(|p| cell(b, p.0)).collect();
    let refs: Vec<&MemberOpenCells> = page_cells.iter().collect();
    let values = emit_prepared_gather(
        b,
        table,
        &decode_cells,
        decode.1,
        &refs,
        page_prefix,
        PreparedMutation::Honest,
    );
    for v in &values {
        fork.absorb_ext(b, *v);
    }
    Ok(fork.sample_ext(b))
}

/// TEST FAULT (feature `r2-fault`, B7a prototype only; must not exist in any PR: it dies with the
/// `ZF_R2_LEAF` switch): `ZF_R2_FAULT` varies the packed cells of [`push_second_occurrence`]
/// (`tail` = the doubled stream's positions `[C, 2·nmax)`), never the emitted program:
/// - `none`: nothing (the control arm, same binary);
/// - `dead`: junk (valid extension words) in every raw cell past `C + nmax` (the full dead blocks:
///   the proof must verify with the unpoisoned proof's level-1 outputs);
/// - `periodic`: the required periodic cell `C + nmax − 1` changed (prove must fail);
/// - `swap`: the second occurrence's first two cells swapped (a factor-only order: must fail);
/// - `last`: the last live half `2C − 1` changed (must fail).
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault(
    tail: &mut [super::word::LfmWord],
    c: usize,
    nmax: usize,
) -> Result<(), String> {
    let Some(fault) = r2_fault_word() else {
        return Ok(());
    };
    let junk = |p: usize| {
        let f = |k: u64| {
            FE::from(
                (p as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(k)
                    >> 3,
            )
        };
        super::word::ext_word(&FEE::new([f(1), f(2), f(3)]))
    };
    let at = |p: usize| p - c;
    if matches!(fault.as_str(), "dead" | "periodic" | "swap" | "last") {
        eprintln!(
            "R2FAULT {fault}: carried tail cells C {c} nmax {nmax}{}",
            if fault == "periodic" && nmax <= c {
                " (vacuous: no periodic cell)"
            } else {
                ""
            }
        );
    }
    match fault.as_str() {
        "none" => {}
        "dead" => {
            for p in c + nmax..2 * nmax {
                tail[at(p)] = junk(p);
            }
        }
        "periodic" if nmax > c => tail[at(c + nmax - 1)] = junk(0xBAD),
        "periodic" => {}
        "swap" => tail.swap(at(c), at(c + 1)),
        "last" => tail[at(2 * c - 1)] = junk(0x1A57),
        // Every other word is a program-side arm (the one list, `R2_FAULT_WORDS`, checked by
        // `r2_fault_word`): the packed cells are honest.
        _ => {}
    }
    Ok(())
}

/// The packer's side of [`emit_carried_entry_in_leaf`]: after the first occurrence (the group's
/// phase-C factor values in member order, = its column values: no shifted table is admitted),
/// the doubled stream's other `2·nmax − C` cells: the periodic extension up to `C + nmax`, then
/// canonical zeros.
pub(crate) fn push_second_occurrence(
    words: &mut Vec<super::word::LfmWord>,
    factor_values: &[Vec<FEE>],
    nmax: usize,
) {
    let first: Vec<&FEE> = factor_values.iter().flatten().collect();
    let c = first.len();
    for k in c..2 * nmax {
        if k < c + nmax {
            words.push(super::word::ext_word(first[k % c]));
        } else {
            words.push(super::word::ext_word(&FEE::zero()));
        }
    }
}

/// D-ROUTE2-OPENINGS piece 8c: a post-squeeze transcript appends the first `count` of `stream`
/// (extensions in NATIVE order: the group's members in member order, each member's columns
/// contiguous) and draws. The segment is the 32-byte seed then `24·count` bytes, so its length is
/// data; no reachable-length one-hot:
///
/// - `count = 8a + b` (bits); the final block is block `f = 3a + f_b` with live length
///   `STREAM_FINAL_LEN[b]` (eight cases); `count ≥ 2` is asserted (`count·(count − 1)` inverted),
///   so the final block is never the first and its flags are `CHUNK_END | ROOT` in every case;
/// - every block feeds the chain raw (item 5, review R-ROUTE2-8C-R2: no dead-block zeroing and
///   no block unary): blocks `k < f` hold live bytes only, so `cv[k]` for `k <= f` is the native
///   state; a block at or past `f` feeds only compressions whose output is never read (only
///   `cv[f]` is), so its raw cells are class (b) (the integrated tail-poison differential on real
///   proofs, `r2e-fault-ok.sh`, and the junk fixtures check it);
/// - every compression is that of `Blake3Std`'s single-chunk chain (`CHUNK_START` on block 0
///   only, also past 1,024 bytes), so `cv[k]` (a lookup table) is the native state after `k`
///   blocks for `k ≤ f`; the chaining value before the final block is `cv[f]`, read at `2f`;
/// - the final block is read raw at `4f` from the blocks' table and, in each case, its halves
///   past the live length are replaced by constant zeros before the final compression (BLAKE3's
///   padding), so every final arm hashes only live bytes and constants; the arm is selected by
///   `b`'s one-hot.
///
/// The caller binds `count` (a function of the descriptor's presence cells). Returns the draw;
/// `tr` leaves after it (the native buffer and cursor).
pub(crate) fn emit_stream_absorb(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    stream: &[Ext],
    count: Felt,
    mutation: StreamMutation,
) -> Ext {
    use super::builder::{B3Block, B3Cv, Cell};
    use crypto::hash::blake3::{BLAKE3_IV, chain};
    // Under BLAKE2b: one final compression at the segment's length, a cell (the data-counter
    // head); the test mutations are BLAKE3's.
    if cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) {
        return super::route2_b2::emit_stream_absorb_b2(b, tr, stream, count);
    }
    let seed = tr
        .squeezed_halves()
        .expect("the stream absorb follows a draw");
    let nmax = stream.len();
    assert!(nmax >= 2, "a stream of at least two values");
    let blocks = stream_blocks(nmax);
    let zero_f = b.felt_const(FE::zero());
    let one_f = b.felt_const(FE::one());
    let count = if mutation == StreamMutation::FixedCount {
        b.felt_const(FE::from(nmax as u64))
    } else {
        count
    };
    // count ≥ 2.
    if mutation != StreamMutation::NoLowerBound {
        let c1 = b.sub(count, one_f);
        let prod = b.mul(count, c1);
        let _ = b.div(one_f, prod);
    }
    let mut halves: Vec<Felt> = seed;
    for v in stream {
        let lanes = b.unpack(v.as_cell());
        for c in &lanes[..3] {
            halves.extend(super::transcript_replay::felt_be_halves(b, *c));
        }
    }
    halves.resize(16 * blocks, zero_f);
    let raw: Vec<[Cell; 4]> = (0..blocks)
        .map(|k| {
            core::array::from_fn(|w| {
                let at = 16 * k + 4 * w;
                b.pack_word([halves[at], halves[at + 1], halves[at + 2], halves[at + 3]])
            })
        })
        .collect();
    // count = 8a + b and the final block's index f = 3a + f_b.
    let nbits = 3 + (usize::BITS - nmax.leading_zeros()) as usize;
    let bits = if mutation == StreamMutation::TruncateCount {
        b.bit_dec(count, nbits)
    } else {
        // 0 ≤ count ≤ nmax: its low bits recompose it, and so do those of `nmax − count`.
        emit_at_most(b, count, nmax, nbits)
    };
    let mut rest = zero_f;
    for (k, bit) in bits.iter().enumerate().skip(3) {
        let w = if mutation == StreamMutation::WrongQuotient {
            (1u64 << (k - 3)) >> 1
        } else {
            1u64 << (k - 3)
        };
        let w = b.felt_const(FE::from(w));
        rest = b.mul_add(bit.as_felt(), w, rest);
    }
    let low: Vec<Felt> = (0..8)
        .map(|r| {
            let mut s = one_f;
            for (k, bit) in bits.iter().enumerate().take(3) {
                let x = bit.as_felt();
                let f = if (r >> k) & 1 == 1 {
                    x
                } else {
                    b.sub(one_f, x)
                };
                s = b.mul(s, f);
            }
            s
        })
        .collect();
    let three = b.felt_const(FE::from(3u64));
    let mut f = b.mul(rest, three);
    for (r, &sel) in low.iter().enumerate() {
        let at = if mutation == StreamMutation::WrongResidue {
            STREAM_FINAL_AT[(r + 1) % 8]
        } else {
            STREAM_FINAL_AT[r]
        };
        if at > 0 {
            let c = b.felt_const(FE::from(at));
            f = b.mul_add(sel, c, f);
        }
    }
    // The chain over every block, raw.
    let iv: [Cell; 2] = core::array::from_fn(|w| {
        b.digest_const(core::array::from_fn(|l| {
            FE::from(u64::from(BLAKE3_IV[4 * w + l]))
        }))
        .as_cell()
    });
    let mut cv: Vec<[Cell; 2]> = vec![iv];
    for (k, words) in raw.iter().enumerate().take(blocks - 1) {
        let block: [Cell; 4] = *words;
        let start = if k == 0 { B3Cv::Iv } else { B3Cv::Words(cv[k]) };
        let flags = chain::block_flags(k, blocks + 1);
        cv.push(b.b3_compress(
            start,
            B3Block::Lanes(block),
            chain::BLOCK_LEN as u8,
            flags as u8,
        ));
    }
    let cv_table = b.cap_table(&cv.iter().flatten().copied().collect::<Vec<_>>());
    let block_table = b.cap_table(&raw.iter().flatten().copied().collect::<Vec<_>>());
    let late = b.add(f, one_f);
    let early = b.sub(f, one_f);
    let (f_cv, f_raw) = match mutation {
        StreamMutation::LateBlock => (late, late),
        StreamMutation::EarlyBlock => (early, early),
        StreamMutation::LateCv => (late, f),
        StreamMutation::LateRaw => (f, late),
        StreamMutation::EarlyCv => (early, f),
        StreamMutation::EarlyRaw => (f, early),
        _ => (f, f),
    };
    let two = b.felt_const(FE::from(2u64));
    let four = b.felt_const(FE::from(4u64));
    let cv_at = b.mul(f_cv, two);
    let prefix: [Cell; 2] = core::array::from_fn(|w| {
        let i = b.add(cv_at, if w == 0 { zero_f } else { one_f });
        b.cap_read_at(cv_table, i)
    });
    let block_at = b.mul(f_raw, four);
    let last: [Cell; 4] = core::array::from_fn(|w| {
        let c = b.felt_const(FE::from(w as u64));
        let i = b.add(block_at, c);
        b.cap_read_at(block_table, i)
    });
    let lanes: Vec<Felt> = last.iter().flat_map(|w| b.unpack(*w)).collect();
    let flags = if mutation == StreamMutation::NoRootFlag {
        (chain::block_flags(1, 2) & !8) as u8
    } else {
        chain::block_flags(1, 2) as u8
    };
    let mut plain: Vec<[Cell; 2]> = Vec::with_capacity(8);
    let mut revs: Vec<[Cell; 2]> = Vec::with_capacity(8);
    for len in STREAM_FINAL_LEN {
        let live = len / 4;
        let block: [Cell; 4] = if mutation == StreamMutation::NoMask {
            last
        } else {
            core::array::from_fn(|w| {
                let l: [Felt; 4] = core::array::from_fn(|i| {
                    if 4 * w + i < live {
                        lanes[4 * w + i]
                    } else {
                        zero_f
                    }
                });
                b.pack_word(l)
            })
        };
        let len = if mutation == StreamMutation::FullFinal {
            64
        } else {
            len
        };
        let (d, r) =
            b.b3_compress_rev(B3Cv::Words(prefix), B3Block::Lanes(block), len as u8, flags);
        plain.push(d);
        revs.push(r);
    }
    let pick = |b: &mut LfmBuilder, outs: &[[Cell; 2]]| -> [Cell; 2] {
        core::array::from_fn(|w| {
            low[1..]
                .iter()
                .zip(&outs[1..])
                .fold(outs[0][w], |acc, (&s, o)| {
                    b.select(Bit(s.addr()), acc, o[w]).0
                })
        })
    };
    let plain = pick(b, &plain);
    let rev = pick(b, &revs);
    let mut next = Vec::with_capacity(8);
    for w in rev {
        next.extend_from_slice(&b.unpack(w));
    }
    *tr = WhirTranscript::from_squeezed_state(super::transcript_replay::SqueezedState {
        halves: next,
        buf: Some(super::edsl::WrapDigest::from_pair(plain[0], plain[1])),
        out_pos: 0,
    });
    tr.sample_ext(b)
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::whir_stacked::{ColumnClaim, emit_weight_at};
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_ext};
    use multilinear::stacking::StackedLayout;

    const LO: usize = 2;
    const CAP: usize = 6;
    const NSTACK_MAX: usize = 12;
    const MAXP: usize = 4;
    const NP: usize = 4;
    const ORD_BITS: usize = 8;
    /// The member slots' kinds, by width.
    const WIDTHS: [usize; 4] = [5, 3, 7, 2];

    fn ext(seed: u64) -> FEE {
        let f = |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
        FEE::new([f(1), f(2), f(3)])
    }

    /// Review R-ROUTE2-PHASEC-LEAF L3 (R-ROUTE2-SHARES D's "live piece on a dead polynomial"):
    /// [`emit_pieces_within_t`] refuses a piece of nonzero width on a polynomial at or past `t`
    /// (round 0's `[t > q]` cells), at every `t = 1..=MAXP`, and admits it at width zero (an
    /// unused piece) or below `t`. Mutant (the call dropped): the refused cases execute, so the
    /// check is what refuses them.
    #[test]
    fn a_live_piece_on_a_dead_polynomial_is_refused() {
        // Arena: live (MAXP), then two pieces' selectors (MAXP each) and widths.
        let program = |check: bool| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
                .with_b3_lean(true);
            let arena = b.declare_arena((3 * MAXP + 2) as u32);
            let mut at = 0u32;
            let mut felt = |b: &mut LfmBuilder| {
                at += 1;
                b.hint_felt(arena, at - 1)
            };
            let live: Vec<Felt> = (0..MAXP).map(|_| felt(&mut b)).collect();
            let zero = b.felt_const(FE::zero());
            let mut pieces = Vec::new();
            let mut cells = Vec::new();
            for _ in 0..2 {
                let sel: Vec<Felt> = (0..MAXP).map(|_| felt(&mut b)).collect();
                let width = felt(&mut b);
                pieces.push((sel, zero));
                cells.push([zero, zero, width]);
            }
            let claim = MemberClaim {
                claims: Vec::new(),
                n: zero,
                pieces,
            };
            let member = MemberOpenCells {
                present: zero,
                ord0: zero,
                pieces: cells,
            };
            if check {
                emit_pieces_within_t(&mut b, &claim, &member, &live);
            }
            let one = b.felt_const(FE::one());
            b.public(one.as_cell());
            compile(b.finish())
        };
        let (honest, mutant) = (program(true), program(false));
        let words = |t: usize, polys: [usize; 2], widths: [u64; 2]| -> Vec<LfmWord> {
            let mut a: Vec<LfmWord> = (0..MAXP)
                .map(|q| base_word(FE::from(u64::from(t > q))))
                .collect();
            for k in 0..2 {
                a.extend((0..MAXP).map(|q| base_word(FE::from(u64::from(q == polys[k])))));
                a.push(base_word(FE::from(widths[k])));
            }
            a
        };
        let mut refused = 0;
        for t in 1..=MAXP {
            for q in 0..MAXP {
                for w in [0u64, 3] {
                    let a = words(t, [0, q], [5, w]);
                    let ok = execute(&honest, &[a.clone()]).is_ok();
                    let want = w == 0 || q < t;
                    assert_eq!(ok, want, "t {t}, second piece on poly {q} width {w}");
                    if !want {
                        refused += 1;
                        assert!(
                            execute(&mutant, &[a]).is_ok(),
                            "t {t} poly {q}: the mutant (no check) executes"
                        );
                    }
                }
            }
        }
        // Each t below MAXP has MAXP - t dead polynomials: 3 + 2 + 1 refused cases.
        assert_eq!(refused, 6, "the refused cases");
    }

    /// One layout: each member's height (0 = absent) and the stack's variables.
    struct Case {
        heights: [usize; 4],
        n_stack: usize,
    }

    impl Case {
        /// The present slots in the group's MEMBER order (canonical: height-descending, stable),
        /// the layout's column order; it differs from the slot order where a later slot is taller.
        fn member_order(&self) -> Vec<usize> {
            let mut v: Vec<usize> = (0..WIDTHS.len()).filter(|&m| self.heights[m] > 0).collect();
            v.sort_by_key(|&m| std::cmp::Reverse(self.heights[m]));
            v
        }
        /// Each slot's first column in member order (0 for an absent slot).
        fn ord0(&self) -> [usize; 4] {
            let mut out = [0usize; 4];
            let mut at = 0;
            for m in self.member_order() {
                out[m] = at;
                at += WIDTHS[m];
            }
            out
        }
        fn layout(&self) -> StackedLayout {
            let h: Vec<usize> = self
                .member_order()
                .into_iter()
                .flat_map(|m| std::iter::repeat_n(self.heights[m], WIDTHS[m]))
                .collect();
            StackedLayout::build(&h, self.n_stack).expect("layout")
        }
        fn at(&self, q: usize) -> Vec<FEE> {
            (0..self.n_stack)
                .map(|i| ext(1000 * self.n_stack as u64 + 100 * q as u64 + i as u64))
                .collect()
        }
        /// The arena: per member its cells, then the padded `at` rows.
        fn words(&self, tamper: Option<(usize, usize)>) -> Vec<LfmWord> {
            let layout = self.layout();
            let ords = self.ord0();
            let mut out = Vec::new();
            for (m, (&w, &n)) in WIDTHS.iter().zip(&self.heights).enumerate() {
                let present = n > 0;
                let ord = ords[m];
                out.push(base_word(FE::from(u64::from(present))));
                out.push(base_word(FE::from(ord as u64)));
                out.extend((0..CAP).map(|i| base_word(FE::from(u64::from(n > i)))));
                let mut pieces = if present {
                    member_pieces(&layout, ord, w, n)
                } else {
                    Vec::new()
                };
                assert!(pieces.len() <= NP, "pieces a member");
                pieces.resize(NP, (0, 0, 0));
                if let Some((tm, tk)) = tamper
                    && tm == m
                {
                    pieces[tk].2 += 1;
                }
                for (p, s, c) in pieces {
                    out.extend([p, s, c].map(|x| base_word(FE::from(x as u64))));
                }
            }
            let np = layout.num_polys();
            assert!(np <= MAXP);
            for q in 0..MAXP {
                let pad = NSTACK_MAX - self.n_stack;
                let at = self.at(q);
                for i in 0..NSTACK_MAX {
                    let v = if q < np && i >= pad {
                        at[i - pad]
                    } else {
                        FEE::zero()
                    };
                    out.push(ext_word(&v));
                }
            }
            out
        }
    }

    fn cases() -> Vec<Case> {
        vec![
            Case {
                heights: [4, 3, 5, 2],
                n_stack: 8,
            },
            Case {
                heights: [6, 2, 3, 6],
                n_stack: 8,
            },
            Case {
                heights: [3, 0, 6, 4],
                n_stack: 9,
            },
            Case {
                heights: [2, 2, 2, 2],
                n_stack: 5,
            },
            Case {
                heights: [5, 6, 0, 3],
                n_stack: 12,
            },
            // One narrow member: absent slots wider than the live count (C = 2 < 3, 5, 7).
            Case {
                heights: [0, 0, 0, 4],
                n_stack: 5,
            },
        ]
    }

    /// One program: the members' shares summed per polynomial from the arena (published first),
    /// then each case's native opening (`emit_weight_at` and the claimed fold) as constants.
    fn program(mutation: ShareMutation) -> crate::lfm::compiler::LfmProgram {
        let cases = cases();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let per_member = 2 + CAP + 3 * NP;
        let arena = b.declare_arena((WIDTHS.len() * per_member + MAXP * NSTACK_MAX) as u32);
        let mut at_i = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at_i += 1;
            b.hint_felt(arena, at_i - 1)
        };
        let members: Vec<(MemberOpenCells, Vec<Felt>)> = WIDTHS
            .iter()
            .map(|_| {
                let present = felt(&mut b);
                let ord0 = felt(&mut b);
                let unary: Vec<Felt> = (0..CAP).map(|_| felt(&mut b)).collect();
                let pieces = (0..NP)
                    .map(|_| [felt(&mut b), felt(&mut b), felt(&mut b)])
                    .collect();
                (
                    MemberOpenCells {
                        present,
                        ord0,
                        pieces,
                    },
                    unary,
                )
            })
            .collect();
        let rows: Vec<Vec<Ext>> = (0..MAXP)
            .map(|_| {
                (0..NSTACK_MAX)
                    .map(|_| {
                        at_i += 1;
                        b.hint_word(arena, at_i - 1).as_ext()
                    })
                    .collect()
            })
            .collect();
        let gamma = b.ext_const(&ext(7));
        let r: Vec<Ext> = (0..CAP).map(|i| b.ext_const(&ext(20 + i as u64))).collect();
        let values: Vec<Vec<Ext>> = WIDTHS
            .iter()
            .enumerate()
            .map(|(m, &w)| {
                (0..w)
                    .map(|j| b.ext_const(&ext(300 + 10 * m as u64 + j as u64)))
                    .collect()
            })
            .collect();
        let table = emit_at_table(&mut b, &rows, NSTACK_MAX, LO, CAP);
        let zero = b.ext_const(&FEE::zero());
        let mut tw = [zero; MAXP];
        let mut tc = vec![zero; MAXP];
        for (m, (cells, unary)) in members.iter().enumerate() {
            let (w, c) = emit_member_share(
                &mut b, &table, gamma, &values[m], &r, unary, cells, ORD_BITS, mutation,
            );
            for q in 0..MAXP {
                tw[q] = b.eadd(tw[q], w[q]);
                tc[q] = b.eadd(tc[q], c[q]);
            }
        }
        for x in tw.iter().chain(&tc) {
            b.public(x.as_cell());
        }
        // The natives.
        for case in &cases {
            let layout = case.layout();
            let present: Vec<usize> = case.member_order();
            let vals: Vec<Ext> = present
                .iter()
                .flat_map(|&m| values[m].iter().copied())
                .collect();
            let points: Vec<&[Ext]> = present
                .iter()
                .flat_map(|&m| std::iter::repeat_n(&r[..case.heights[m]], WIDTHS[m]))
                .collect();
            let powers = crate::lfm::whir_poly::emit_challenge_powers(&mut b, gamma, vals.len());
            let claims: Vec<ColumnClaim<'_>> = points
                .iter()
                .zip(&powers)
                .map(|(p, &w)| ColumnClaim {
                    point: p,
                    weight: w,
                })
                .collect();
            let np = layout.num_polys();
            let pl = layout.placements();
            let mut ws = Vec::new();
            let mut cs = Vec::new();
            for q in 0..MAXP {
                if q < np {
                    let at: Vec<Ext> = case.at(q).iter().map(|x| b.ext_const(x)).collect();
                    ws.push(emit_weight_at(&mut b, &layout, q, &claims, &at));
                    let mut acc = zero;
                    for c in (0..vals.len()).filter(|&c| pl[c].poly == q) {
                        acc = b.emul_add(powers[c], vals[c], acc);
                    }
                    cs.push(acc);
                } else {
                    ws.push(zero);
                    cs.push(zero);
                }
            }
            for x in ws.iter().chain(&cs) {
                b.public(x.as_cell());
            }
        }
        compile(b.finish())
    }

    fn run(p: &crate::lfm::compiler::LfmProgram, words: Vec<LfmWord>) -> Result<Vec<FEE>, String> {
        execute(p, &[words])
            .map(|e| {
                e.public_words
                    .iter()
                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                    .collect()
            })
            .map_err(|e| format!("{e:?}"))
    }

    /// ★ Route 2, the opening's claimed / weight side at data layout: ONE program sums four member
    /// slots' shares (widths 5, 3, 7, 2; heights, presence, ordinals and pieces as arena cells;
    /// the chain points as arena rows) and equals the native stacked opening (`emit_weight_at`
    /// and the claimed fold over the group's `StackedLayout`) polynomial by polynomial on five
    /// layouts: stacks of 5 to 12 variables, one to four polynomials, members cut across
    /// polynomials, absent members. Refused: a piece one column wider (the widths must cover the
    /// kind), a present member below the floor. Mutants `OrdinalZero` and `HighUnshifted` move
    /// the result.
    #[test]
    fn member_shares_at_data_layout_are_the_native_opening() {
        let honest = program(ShareMutation::Honest);
        let cases = cases();
        let k = 2 * MAXP;
        for (i, case) in cases.iter().enumerate() {
            let got = run(&honest, case.words(None)).unwrap_or_else(|e| panic!("case {i}: {e}"));
            let native = &got[k * (1 + i)..k * (2 + i)];
            assert_eq!(&got[..k], native, "case {i}: the native opening");
            assert!(
                native.iter().any(|x| *x != FEE::zero()),
                "case {i}: nonzero"
            );
            let np = case.layout().num_polys();
            let pieces = case
                .member_order()
                .into_iter()
                .map(|m| {
                    member_pieces(&case.layout(), case.ord0()[m], WIDTHS[m], case.heights[m]).len()
                })
                .max()
                .unwrap_or(0);
            println!(
                "OPEN case {i}: heights {:?} n_stack {} polys {np}, most pieces a member {pieces}",
                case.heights, case.n_stack
            );
            // A piece one column wider.
            let m = (0..WIDTHS.len())
                .find(|&m| case.heights[m] > 0)
                .expect("one");
            assert!(
                run(&honest, case.words(Some((m, 0)))).is_err(),
                "case {i}: wider piece"
            );
        }
        // A present member below the floor: case 0 with member 3 at height 1.
        let mut low = Case {
            heights: [4, 3, 5, 1],
            n_stack: 8,
        }
        .words(None);
        let _ = &mut low;
        assert!(run(&honest, low).is_err(), "below the floor");
        println!("OPEN program: {} instructions", honest.instrs.len());
        for mutation in [ShareMutation::OrdinalZero, ShareMutation::HighUnshifted] {
            let p = program(mutation);
            let moved = cases.iter().enumerate().any(|(i, case)| {
                run(&p, case.words(None))
                    .map_or(true, |got| got[..k] != got[k * (1 + i)..k * (2 + i)])
            });
            assert!(moved, "{mutation:?} is load-bearing");
        }
    }

    /// Review R-ROUTE2-SHARES M1 (a): heights `0..=cap` at `lo = 0`, a ONE-ROW member (height 0)
    /// in a stack as tall as the table's row (no left pad, so the member's top high coordinate is
    /// live): the shares equal the native opening at every polynomial; the wrong fix
    /// `LoOneNoFloor` (table at `lo = 1`, floor dropped) executes with another weight.
    #[test]
    fn member_shares_at_lo_zero_take_a_one_row_member() {
        const N: usize = 7;
        const W: [usize; 3] = [3, 2, 4];
        const H: [usize; 3] = [5, 2, 0];
        let layout = {
            let h: Vec<usize> = W
                .iter()
                .zip(&H)
                .flat_map(|(&w, &n)| std::iter::repeat_n(n, w))
                .collect();
            StackedLayout::build(&h, N).expect("layout")
        };
        let np = layout.num_polys();
        let build = |lo: usize, mutation: ShareMutation| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
                .with_b3_lean(true);
            let one = b.felt_const(FE::one());
            let zero_f = b.felt_const(FE::zero());
            let gamma = b.ext_const(&ext(7));
            let r: Vec<Ext> = (0..N).map(|i| b.ext_const(&ext(20 + i as u64))).collect();
            let at: Vec<Ext> = (0..N).map(|i| b.ext_const(&ext(500 + i as u64))).collect();
            let zero = b.ext_const(&FEE::zero());
            let rows: Vec<Vec<Ext>> = (0..MAXP)
                .map(|q| if q < np { at.clone() } else { vec![zero; N] })
                .collect();
            let table = emit_at_table(&mut b, &rows, N, lo, N);
            let mut tw = [zero; MAXP];
            let mut tc = vec![zero; MAXP];
            let mut ord = 0;
            let mut all_values = Vec::new();
            for (m, (&w, &n)) in W.iter().zip(&H).enumerate() {
                let values: Vec<Ext> = (0..w)
                    .map(|j| b.ext_const(&ext(300 + 10 * m as u64 + j as u64)))
                    .collect();
                all_values.extend(values.iter().copied());
                let mut pieces: Vec<[Felt; 3]> = member_pieces(&layout, ord, w, n)
                    .into_iter()
                    .map(|(p, st, c)| [p, st, c].map(|x| b.felt_const(FE::from(x as u64))))
                    .collect();
                pieces.resize(MEMBER_PIECES, [zero_f; 3]);
                let cells = MemberOpenCells {
                    present: one,
                    ord0: b.felt_const(FE::from(ord as u64)),
                    pieces,
                };
                let unary: Vec<Felt> = (0..N).map(|x| if x < n { one } else { zero_f }).collect();
                let (wq, cq) = emit_member_share(
                    &mut b, &table, gamma, &values, &r, &unary, &cells, ORD_BITS, mutation,
                );
                for q in 0..MAXP {
                    tw[q] = b.eadd(tw[q], wq[q]);
                    tc[q] = b.eadd(tc[q], cq[q]);
                }
                ord += w;
            }
            for x in tw.iter().chain(&tc) {
                b.public(x.as_cell());
            }
            // The native opening.
            let points: Vec<&[Ext]> = W
                .iter()
                .zip(&H)
                .flat_map(|(&w, &n)| std::iter::repeat_n(&r[..n], w))
                .collect();
            let powers =
                crate::lfm::whir_poly::emit_challenge_powers(&mut b, gamma, all_values.len());
            let claims: Vec<ColumnClaim<'_>> = points
                .iter()
                .zip(&powers)
                .map(|(p, &w)| ColumnClaim {
                    point: p,
                    weight: w,
                })
                .collect();
            let pl = layout.placements();
            let mut ws = Vec::new();
            let mut cs = Vec::new();
            for q in 0..MAXP {
                if q < np {
                    ws.push(emit_weight_at(&mut b, &layout, q, &claims, &at));
                    let mut acc = zero;
                    for c in (0..all_values.len()).filter(|&c| pl[c].poly == q) {
                        acc = b.emul_add(powers[c], all_values[c], acc);
                    }
                    cs.push(acc);
                } else {
                    ws.push(zero);
                    cs.push(zero);
                }
            }
            for x in ws.iter().chain(&cs) {
                b.public(x.as_cell());
            }
            compile(b.finish())
        };
        let k = 2 * MAXP;
        let run = |p: &crate::lfm::compiler::LfmProgram| -> Result<Vec<FEE>, String> {
            execute(p, &[])
                .map(|e| {
                    e.public_words
                        .iter()
                        .map(|(_, w)| word_as_ext(w).expect("ext"))
                        .collect()
                })
                .map_err(|e| format!("{e:?}"))
        };
        let got = run(&build(0, ShareMutation::Honest)).expect("lo = 0 executes");
        assert_eq!(&got[..k], &got[k..], "lo = 0: the native opening");
        assert!(got[..MAXP].iter().any(|x| *x != FEE::zero()), "nonzero");
        // The wrong fix: refused where the one-row member's start needs the top bit (the start's
        // recomposition, review R-ROUTE2-PHASEC-LEAF (1)), or executing with another weight.
        let Ok(bad) = run(&build(1, ShareMutation::LoOneNoFloor)) else {
            assert!(
                run(&build(1, ShareMutation::Honest)).is_err(),
                "lo = 1 refuses a present one-row member"
            );
            return;
        };
        assert_eq!(
            &bad[MAXP..k],
            &bad[k + MAXP..],
            "the claims do not read the point"
        );
        assert_ne!(
            &bad[..MAXP],
            &bad[k..k + MAXP],
            "LoOneNoFloor moves the weight"
        );
        // At lo = 1 with the floor kept the one-row member is refused (the 44f1ca1ec failure).
        assert!(
            run(&build(1, ShareMutation::Honest)).is_err(),
            "lo = 1 refuses a present one-row member"
        );
    }

    /// Arena (after the members' cells and one data point for every polynomial): the members'
    /// column values (17), four answers, four `e_p`, the commit OOD point left-padded (12), `t`.
    fn entry_words(case: &Case, seed: u64) -> Vec<LfmWord> {
        let mut out = case.words(None);
        let per_member = 2 + CAP + 3 * NP;
        let rows_at = WIDTHS.len() * per_member;
        let np = case.layout().num_polys();
        let pad = NSTACK_MAX - case.n_stack;
        let at0 = case.at(0);
        for q in 0..MAXP {
            for i in 0..NSTACK_MAX {
                let v = if q < np && i >= pad {
                    at0[i - pad]
                } else {
                    FEE::zero()
                };
                out[rows_at + q * NSTACK_MAX + i] = ext_word(&v);
            }
        }
        // The column stream in member order, extended periodically over the doubled capacity
        // (its second occurrence after it) and the partition walk (the member order, its
        // unary); no block unary since item 5.
        let ncols: usize = WIDTHS.iter().sum();
        let order = case.member_order();
        let mut cols: Vec<FEE> = Vec::new();
        for &m in &order {
            for j in 0..WIDTHS[m] {
                cols.push(ext(seed + 300 + 10 * m as u64 + j as u64));
            }
        }
        let live = cols.len();
        for k in 0..2 * ncols {
            out.push(ext_word(&if k < live + ncols {
                cols[k % live]
            } else {
                FEE::zero()
            }));
        }
        for i in 0..WIDTHS.len() {
            out.push(base_word(FE::from(
                order.get(i).copied().unwrap_or(0) as u64
            )));
        }
        for i in 0..WIDTHS.len() {
            out.push(base_word(FE::from(u64::from(i < order.len()))));
        }
        let f = 3 * (2 * live / 8) + [0usize, 0, 1, 1, 1, 2, 2, 3][2 * live % 8];
        for k in 0..stream_blocks(2 * ncols) {
            out.push(base_word(FE::from(u64::from(k < f))));
        }
        for p in 0..MAXP {
            out.push(ext_word(&if p < np {
                ext(seed + 50 + p as u64)
            } else {
                FEE::zero()
            }));
        }
        for p in 0..MAXP {
            let e = match (np, p) {
                (1, 0) => FEE::one(),
                (_, p) if p < np && np > 1 => ext(seed + 60 + p as u64),
                _ => FEE::zero(),
            };
            out.push(ext_word(&e));
        }
        for i in 0..NSTACK_MAX {
            out.push(ext_word(&if i >= pad {
                ext(seed + 80 + i as u64)
            } else {
                FEE::zero()
            }));
        }
        out.push(base_word(FE::from(np as u64)));
        out
    }

    fn prefix(b: &mut LfmBuilder) -> WhirTranscript {
        let mut tr = WhirTranscript::for_builder(b);
        let x = b.ext_const(&ext(0xFEED));
        tr.absorb_ext(b, x);
        let _ = tr.sample_ext(b);
        tr
    }

    /// Bounded (`native = None`, one program) or the native stacked opening's entry and closing
    /// for `case`; publishes γ, γ′, the claimed sum, the weight and the next draw.
    fn entry_program(
        native: Option<&Case>,
        mutation: EntryMutation,
    ) -> crate::lfm::compiler::LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let per_member = 2 + CAP + 3 * NP;
        let ncols: usize = WIDTHS.iter().sum();
        let len = WIDTHS.len() * per_member
            + MAXP * NSTACK_MAX
            + 2 * ncols
            + 2 * WIDTHS.len()
            + stream_blocks(2 * ncols)
            + 2 * MAXP
            + NSTACK_MAX
            + 1;
        let arena = b.declare_arena(len as u32);
        let mut at_i = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at_i += 1;
            b.hint_felt(arena, at_i - 1)
        };
        let members: Vec<(MemberOpenCells, Vec<Felt>)> = WIDTHS
            .iter()
            .map(|_| {
                let present = felt(&mut b);
                let ord0 = felt(&mut b);
                let unary: Vec<Felt> = (0..CAP).map(|_| felt(&mut b)).collect();
                let pieces = (0..NP)
                    .map(|_| [felt(&mut b), felt(&mut b), felt(&mut b)])
                    .collect();
                (
                    MemberOpenCells {
                        present,
                        ord0,
                        pieces,
                    },
                    unary,
                )
            })
            .collect();
        let mut ext_at = |b: &mut LfmBuilder| Ext(felt(b).0);
        let rows: Vec<Vec<Ext>> = (0..MAXP)
            .map(|_| (0..NSTACK_MAX).map(|_| ext_at(&mut b)).collect())
            .collect();
        let doubled: Vec<Ext> = (0..2 * ncols).map(|_| ext_at(&mut b)).collect();
        let walk: Vec<Felt> = (0..WIDTHS.len()).map(|_| Felt(ext_at(&mut b).0)).collect();
        let live_steps: Vec<Felt> = (0..WIDTHS.len()).map(|_| Felt(ext_at(&mut b).0)).collect();
        let _full: Vec<Felt> = (0..stream_blocks(2 * ncols))
            .map(|_| Felt(ext_at(&mut b).0))
            .collect();
        let answers: Vec<Ext> = (0..MAXP).map(|_| ext_at(&mut b)).collect();
        let eqs: Vec<Ext> = (0..MAXP).map(|_| ext_at(&mut b)).collect();
        let ood: Vec<Ext> = (0..NSTACK_MAX).map(|_| ext_at(&mut b)).collect();
        let t = felt(&mut b);
        let r: Vec<Ext> = (0..CAP).map(|i| b.ext_const(&ext(20 + i as u64))).collect();
        let mut tr = prefix(&mut b);
        let outs: Vec<Ext> = match native {
            None => {
                let slots: Vec<OpeningSlot<'_>> = members
                    .iter()
                    .zip(WIDTHS)
                    .map(|((c, _), w)| (c, w))
                    .collect();
                let table = emit_stream_table(&mut b, &doubled);
                let gamma = emit_opening_entry(
                    &mut b,
                    &mut tr,
                    &table,
                    &slots,
                    &walk,
                    &live_steps,
                    mutation,
                );
                let values: Vec<Vec<Ext>> = members
                    .iter()
                    .zip(WIDTHS)
                    .map(|((c, _), w)| emit_member_columns(&mut b, &table, c.present, c.ord0, w))
                    .collect();
                let oh = emit_value_onehot(&mut b, t, &[1, 2, 3, 4]);
                let setup = emit_round0_setup(&mut b, &oh, LeafMutation::Honest);
                let (gp, acc) = emit_answer_share(&mut b, &mut tr, &answers, &setup);
                let table = emit_at_table(&mut b, &rows, NSTACK_MAX, LO, CAP);
                let zero = b.ext_const(&FEE::zero());
                let (mut tw, mut tc) = (vec![zero; MAXP], vec![zero; MAXP]);
                for (m, (cells, unary)) in members.iter().enumerate() {
                    let (w, c) = emit_member_share(
                        &mut b,
                        &table,
                        gamma,
                        &values[m],
                        &r,
                        unary,
                        cells,
                        ORD_BITS,
                        ShareMutation::Honest,
                    );
                    for q in 0..MAXP {
                        tw[q] = b.eadd(tw[q], w[q]);
                        tc[q] = b.eadd(tc[q], c[q]);
                    }
                }
                let eq_ood = crate::lfm::whir_poly::emit_eq_eval(&mut b, &ood, &rows[0]);
                let (claimed, weight) =
                    emit_opening_closing(&mut b, &tw, &tc, acc, gp, &eqs, eq_ood);
                vec![gamma, gp, claimed, weight]
            }
            Some(case) => {
                let layout = case.layout();
                let np = layout.num_polys();
                let pad = NSTACK_MAX - case.n_stack;
                let present: Vec<usize> = case.member_order();
                let live: usize = present.iter().map(|&m| WIDTHS[m]).sum();
                let vals: Vec<Ext> = doubled[..live].to_vec();
                // Phase C's factor occurrence, then the stacked entry's column occurrence.
                for v in vals.iter().chain(&vals) {
                    tr.absorb_ext(&mut b, *v);
                }
                let gamma = tr.sample_ext(&mut b);
                let powers =
                    crate::lfm::whir_poly::emit_challenge_powers(&mut b, gamma, vals.len());
                let gp = tr.sample_ext(&mut b);
                let mut scales = crate::lfm::whir_poly::emit_challenge_powers(&mut b, gp, np + 1);
                scales.remove(0);
                let points: Vec<&[Ext]> = present
                    .iter()
                    .flat_map(|&m| std::iter::repeat_n(&r[..case.heights[m]], WIDTHS[m]))
                    .collect();
                let claims: Vec<ColumnClaim<'_>> = points
                    .iter()
                    .zip(&powers)
                    .map(|(p, &w)| ColumnClaim {
                        point: p,
                        weight: w,
                    })
                    .collect();
                let zero = b.ext_const(&FEE::zero());
                let mut claimed = zero;
                for (c, v) in vals.iter().enumerate() {
                    claimed = b.emul_add(powers[c], *v, claimed);
                }
                for i in 0..np {
                    claimed = b.emul_add(scales[i], answers[i], claimed);
                }
                let data: Vec<Ext> = rows[0][pad..].to_vec();
                let eq = crate::lfm::whir_poly::emit_eq_eval(&mut b, &ood[pad..], &data);
                let weight = if np == 1 {
                    let w = emit_weight_at(&mut b, &layout, 0, &claims, &data);
                    b.emul_add(scales[0], eq, w)
                } else {
                    let mut total = zero;
                    let mut scale = zero;
                    for p in 0..np {
                        let w = emit_weight_at(&mut b, &layout, p, &claims, &data);
                        total = b.emul_add(eqs[p], w, total);
                        scale = b.emul_add(eqs[p], scales[p], scale);
                    }
                    b.emul_add(scale, eq, total)
                };
                vec![gamma, gp, claimed, weight]
            }
        };
        let next = tr.sample_ext(&mut b);
        for x in outs.iter().chain([&next]) {
            b.public(x.as_cell());
        }
        compile(b.finish())
    }

    /// Review R-ROUTE2-8C-R2 (high): the walk's three reads are one slot's record. The review's
    /// counterexample: live slots of widths 1 and 2 at starts 0 and 2 (column 1 uncovered),
    /// count 3; under the round-1 flat table a step index `s = 2/3` (in the field) reads the
    /// triple `(width_0, present_1, ord0_1) = (1, 1, 2)` that passes the presence and position
    /// checks. Refused now (the index is not a row of the field tables); executed under the
    /// `FlatTable` mutant. The honest record (starts 0, 1) executes and its last step reads the
    /// last row; a whole-slot index at the forged start is refused in both.
    #[test]
    fn a_walk_triple_across_records_is_refused() {
        let build = |mutation: EntryMutation| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
                .with_b3_lean(true);
            let arena = b.declare_arena(8);
            let f: Vec<Felt> = (0..8).map(|i| b.hint_felt(arena, i)).collect();
            let cells = [
                MemberOpenCells {
                    present: f[0],
                    ord0: f[1],
                    pieces: Vec::new(),
                },
                MemberOpenCells {
                    present: f[2],
                    ord0: f[3],
                    pieces: Vec::new(),
                },
            ];
            let slots: Vec<OpeningSlot<'_>> = vec![(&cells[0], 1), (&cells[1], 2)];
            let count = emit_member_partition(&mut b, &slots, &f[4..6], &f[6..8], mutation);
            b.public(count.as_cell());
            compile(b.finish())
        };
        let honest = build(EntryMutation::Honest);
        let flat = build(EntryMutation::FlatTable);
        let words = |v: [FE; 8]| -> Vec<LfmWord> { v.iter().map(|&x| base_word(x)).collect() };
        let n = |x: u64| FE::from(x);
        let good = words([n(1), n(0), n(1), n(1), n(0), n(1), n(1), n(1)]);
        assert_eq!(
            run(&honest, good.clone()).expect("honest"),
            vec![FEE::from(3u64)]
        );
        assert_eq!(
            run(&flat, good).expect("flat honest"),
            vec![FEE::from(3u64)]
        );
        let two_thirds = n(2) * n(3).inv().expect("invertible");
        let forged = words([n(1), n(0), n(1), n(2), n(0), two_thirds, n(1), n(1)]);
        assert!(
            run(&honest, forged.clone()).is_err(),
            "a cross-record triple"
        );
        assert_eq!(
            run(&flat, forged).expect("FlatTable executes the cross-record triple"),
            vec![FEE::from(3u64)],
            "FlatTable: count 3 with column 1 uncovered"
        );
        let whole = words([n(1), n(0), n(1), n(2), n(0), n(1), n(1), n(1)]);
        assert!(
            run(&honest, whole.clone()).is_err(),
            "the forged start, whole index"
        );
        assert!(
            run(&flat, whole).is_err(),
            "FlatTable: the forged start, whole index"
        );
    }

    /// ★ D-ROUTE2-OPENINGS piece 8 (the group's opening entry and closing at data layout),
    /// corrected by review R-ROUTE2-8C: ONE program checks the members' partition of the column
    /// stream, absorbs the phase-C factor occurrence and the column occurrence as one segment
    /// ([`emit_carried_absorb`]), draws γ and γ′, reads each slot's columns at its ordinal,
    /// sums the members' shares, the answers' share and the OOD term with round 0's `e_p`, and
    /// equals the native (the factor values absorbed as phase C does, then
    /// `emit_stacked_verify_chains`' absorbs, draws, claimed fold and weight closure, singleton or
    /// grouped) on the five layouts (one to three polynomials, members across polynomials,
    /// absent members, a same-height tie; member order differs from slot order in four): γ, γ′,
    /// claimed, weight and the next draw.
    ///
    /// Refused: overlapping starts, a start shifted by one, a walk step at another slot, a walk one
    /// step short, an absent slot's nonzero ordinal or piece, a changed first-occurrence column.
    /// Successful executions that move the result: a slot-order stream written consistently in
    /// both occurrences (the `FactorSlotOrder` layout), a replaced column in both occurrences.
    /// Mutants: `AbsorbAll` moves the draws where a member is absent; `NoPartition` executes
    /// overlapping starts and moves the claimed sum; `AbsentFree` executes a nonzero absent
    /// ordinal with the native result (gated reads) and a nonzero absent piece, and executes two
    /// absent pieces whose widths cancel in the field (1 and p - 1) with a MOVED result: the
    /// share reads absent pieces without a presence gate, so the zero checks are load-bearing
    /// (review R-ROUTE2-8C-R2 ruling (c)).
    #[test]
    fn the_group_opening_entry_and_closing_are_native() {
        let honest = entry_program(None, EntryMutation::Honest);
        let all = entry_program(None, EntryMutation::AbsorbAll);
        let no_partition = entry_program(None, EntryMutation::NoPartition);
        let absent_free = entry_program(None, EntryMutation::AbsentFree);
        let per_member = 2 + CAP + 3 * NP;
        let ncols: usize = WIDTHS.iter().sum();
        let doubled_at = WIDTHS.len() * per_member + MAXP * NSTACK_MAX;
        let walk_at = doubled_at + 2 * ncols;
        let live_at = walk_at + WIDTHS.len();
        let mut moved = false;
        let mut overlap_moved = false;
        let mut absent_seen = false;
        for (i, case) in cases().iter().enumerate() {
            let seed = 1000 * i as u64;
            let a = entry_words(case, seed);
            let want = run(&entry_program(Some(case), EntryMutation::Honest), a.clone())
                .unwrap_or_else(|e| panic!("native case {i}: {e}"));
            let got = run(&honest, a.clone()).unwrap_or_else(|e| panic!("case {i}: {e}"));
            assert_eq!(got, want, "case {i}");
            moved |= run(&all, a.clone()).map_or(true, |x| x != got);
            let order = case.member_order();
            let live: usize = order.iter().map(|&m| WIDTHS[m]).sum();
            let col = |m: usize, j: usize| ext(seed + 300 + 10 * m as u64 + j as u64);
            // A stream written in slot order in both occurrences (periodic, so it executes).
            let mut slot_order = order.clone();
            slot_order.sort_unstable();
            if order != slot_order {
                let cols: Vec<FEE> = slot_order
                    .iter()
                    .flat_map(|&m| (0..WIDTHS[m]).map(move |j| (m, j)))
                    .map(|(m, j)| col(m, j))
                    .collect();
                let mut bad = a.clone();
                for k in 0..live + ncols {
                    bad[doubled_at + k] = ext_word(&cols[k % live]);
                }
                let r = run(&honest, bad).expect("a periodic slot-order stream executes");
                assert_ne!(r, got, "case {i}: a slot-order stream is not the native");
            }
            // A replaced column, in both occurrences: executes, moves the result.
            let mut bad = a.clone();
            for k in (0..live + ncols).filter(|k| k % live == 0) {
                bad[doubled_at + k] = ext_word(&ext(0xBAD));
            }
            let r = run(&honest, bad).expect("a consistent replaced column executes");
            assert_ne!(r, got, "case {i}: a replaced column");
            // A changed first-occurrence column alone: refused (the copy check).
            let mut bad = a.clone();
            bad[doubled_at] = ext_word(&ext(0xBAD));
            assert!(
                run(&honest, bad).is_err(),
                "case {i}: first occurrence alone"
            );
            if order.len() < 2 {
                // One member (absent slots wider than C): its start shifted, the walk short.
                let mut bad = a.clone();
                bad[order[0] * per_member + 1] = base_word(FE::one());
                assert!(run(&honest, bad).is_err(), "case {i}: shifted start");
                let mut bad = a.clone();
                bad[live_at] = base_word(FE::zero());
                assert!(run(&honest, bad).is_err(), "case {i}: walk short");
                continue;
            }
            // Two present slots at the same start (overlap); one start shifted by one.
            let (m0, m1) = (order[0], order[1]);
            let mut bad = a.clone();
            bad[m1 * per_member + 1] = bad[m0 * per_member + 1];
            assert!(run(&honest, bad.clone()).is_err(), "case {i}: overlap");
            overlap_moved |= run(&no_partition, bad).is_ok_and(|x| x != got);
            let mut bad = a.clone();
            let ord = case.ord0()[m1] as u64;
            bad[m1 * per_member + 1] = base_word(FE::from(ord + 1));
            assert!(run(&honest, bad).is_err(), "case {i}: shifted start");
            // The walk: a step at another slot; one live step short.
            let mut bad = a.clone();
            bad[walk_at] = base_word(FE::from(order[1] as u64));
            assert!(run(&honest, bad).is_err(), "case {i}: walk step");
            let mut bad = a.clone();
            bad[live_at + order.len() - 1] = base_word(FE::zero());
            assert!(run(&honest, bad).is_err(), "case {i}: walk short");
            // An absent slot's nonzero ordinal or piece.
            if let Some(m) = (0..WIDTHS.len()).find(|&m| case.heights[m] == 0) {
                absent_seen = true;
                let mut bad = a.clone();
                bad[m * per_member + 1] = base_word(FE::one());
                assert!(
                    run(&honest, bad.clone()).is_err(),
                    "case {i}: absent ordinal"
                );
                assert_eq!(
                    run(&absent_free, bad).expect("AbsentFree executes"),
                    got,
                    "case {i}: gated reads keep the native result"
                );
                let mut bad = a.clone();
                bad[m * per_member + 2 + CAP] = base_word(FE::one());
                assert!(run(&honest, bad.clone()).is_err(), "case {i}: absent piece");
                // Review R-ROUTE2-8C-R2 (c): under AbsentFree the nonzero absent piece executes
                // (the zero checks are what refuse it).
                assert!(
                    run(&absent_free, bad).is_ok(),
                    "case {i}: AbsentFree executes a nonzero absent piece"
                );
                // Two absent pieces whose widths cancel in the field (1 and p - 1): the width
                // sum alone passes; the zero checks refuse.
                let mut bad = a.clone();
                bad[m * per_member + 2 + CAP + 2] = base_word(FE::one());
                bad[m * per_member + 2 + CAP + 5] = base_word(-FE::one());
                assert!(
                    run(&honest, bad.clone()).is_err(),
                    "case {i}: cancelling widths"
                );
                // Since review R-ROUTE2-PHASEC-LEAF (1) the run weight recomposes each width from
                // its bits, so a field-negative width (p − 1) is refused even under AbsentFree: a
                // second barrier behind the absent-zero checks (before it, this executed with a
                // moved result; the single nonzero absent piece above still shows AbsentFree
                // executes what the zero checks refuse).
                assert!(
                    run(&absent_free, bad).is_err(),
                    "case {i}: cancelling absent widths refused by the width recomposition"
                );
            }
        }
        let permuted = cases()
            .iter()
            .filter(|c| {
                let o = c.member_order();
                o.windows(2).any(|w| w[0] > w[1])
            })
            .count();
        assert!(
            permuted >= 4,
            "the fixture permutes member order ({permuted} of 6)"
        );
        assert!(absent_seen, "a case with an absent member");
        assert!(
            cases().iter().any(|c| {
                let live: usize = c.member_order().iter().map(|&m| WIDTHS[m]).sum();
                (0..WIDTHS.len()).any(|m| c.heights[m] == 0 && WIDTHS[m] > live)
            }),
            "a case with an absent slot wider than the live count"
        );
        assert!(moved, "AbsorbAll is load-bearing");
        assert!(overlap_moved, "NoPartition is load-bearing");
        println!("ENTRY program {} instructions", honest.instrs.len());
    }

    /// ★ Review R-ROUTE2-ADMISSION condition 7: the tuple program's `count` comes from the presence
    /// cells (`Σ present_s · W_s`), held to the stream by the partition walk. Refused on every case
    /// with an absent member: an absent slot claimed present (its ordinal and pieces still the
    /// canonical zeros: the count grows by its width, the walk never visits it), and a present
    /// member claimed absent with canonical absent metadata (the count shrinks, the walk still
    /// visits it), each also with the stream written periodic at the new count. Mutant:
    /// `NoPartition` EXECUTES the shrunk count with the draws moved (a member dropped from the
    /// absorb and the sums), so the walk is what binds the count to the presence cells; the grown
    /// count it still refuses (the claimed slot's own height and piece cells).
    #[test]
    fn the_count_comes_from_the_presence_cells() {
        let honest = entry_program(None, EntryMutation::Honest);
        let no_partition = entry_program(None, EntryMutation::NoPartition);
        let per_member = 2 + CAP + 3 * NP;
        let ncols: usize = WIDTHS.iter().sum();
        let doubled_at = WIDTHS.len() * per_member + MAXP * NSTACK_MAX;
        let mut checked = 0;
        let mut moved = false;
        for (i, case) in cases().iter().enumerate() {
            let order = case.member_order();
            let Some(absent) = (0..WIDTHS.len()).find(|m| !order.contains(m)) else {
                continue;
            };
            let a = entry_words(case, 1000 * i as u64);
            let got = run(&honest, a.clone()).unwrap_or_else(|e| panic!("case {i}: {e}"));
            let live: usize = order.iter().map(|&m| WIDTHS[m]).sum();
            let mut bad = a.clone();
            bad[absent * per_member] = base_word(FE::one());
            assert!(
                run(&honest, bad.clone()).is_err(),
                "case {i}: absent claimed present"
            );
            // The same claim with the stream written periodic at the grown count (the live
            // columns, then the absent slot's width of other cells): the partition alone refuses.
            let grown = live + WIDTHS[absent];
            let base: Vec<LfmWord> = (0..grown)
                .map(|k| {
                    if k < live {
                        a[doubled_at + k]
                    } else {
                        ext_word(&ext(0xAB + k as u64))
                    }
                })
                .collect();
            for k in 0..grown + ncols {
                bad[doubled_at + k] = base[k % grown];
            }
            assert!(
                run(&honest, bad.clone()).is_err(),
                "case {i}: grown count, periodic stream"
            );
            assert!(
                run(&no_partition, bad).is_err(),
                "case {i}: the claimed slot's own cells"
            );
            // The last member in member order claimed absent with canonical absent metadata
            // (presence, ordinal, height unary and pieces zero) and the stream written periodic
            // at the shrunk count (its columns, the tail of the first occurrence, dropped).
            let m = order[order.len() - 1];
            let mut bad = a.clone();
            for k in 0..per_member {
                bad[m * per_member + k] = base_word(FE::zero());
            }
            let shrunk = live - WIDTHS[m];
            if shrunk >= 2 {
                let base: Vec<LfmWord> = (0..shrunk).map(|k| a[doubled_at + k]).collect();
                for k in 0..2 * ncols {
                    bad[doubled_at + k] = if k < shrunk + ncols {
                        base[k % shrunk]
                    } else {
                        base_word(FE::zero())
                    };
                }
                let r = run(&no_partition, bad.clone());
                moved |= r.is_ok_and(|x| x != got);
            }
            assert!(
                run(&honest, bad).is_err(),
                "case {i}: present claimed absent"
            );
            checked += 1;
        }
        assert!(checked >= 1, "a case with an absent member");
        assert!(
            moved,
            "NoPartition executes a shrunk count with the draws moved"
        );
    }
}

/// Route 2's prepared stack, as the entry fixes it: one stack in the page group (the last
/// group, class P) holding DECODE at the group's first position and the ELF's dense page tables
/// contiguous after a data offset; its shapes, stack variables and polynomial count are
/// constants of the ELF (MEASURED one shape over the 51 v0.3.1 statements:
/// `route2_routing::tests::route2_prepared_stacks_of_fresh_statements`), so its roots and its
/// chain are the entry's constants and only the offset of the first dense page is data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreparedShape {
    /// DECODE's prepared `(columns, variables)`.
    pub decode: (usize, usize),
    /// The dense pages' count and prepared `(columns, variables)`.
    pub pages: usize,
    pub page: (usize, usize),
    pub n_stack: usize,
    pub polys: usize,
}

/// Admission (host): the statement's prepared stacks, each `(group, class, tables)` with tables
/// `(position in the group, kind, prepared (columns, variables))` in stack order, as route 2
/// admits them ([`PreparedShape`]); returns the shape and the first dense page's position. A named
/// refusal otherwise: no stack or more than one, a stack outside the last group or a group that
/// is not P, DECODE not first or not at position 0, a non-page table after it, pages not
/// contiguous, pages of two shapes. `n_stack` and `polys` are the stack's layout's (functions of
/// the shapes); the entry compares the whole shape with its constant.
pub(crate) fn check_prepared_stacks(
    stacks: &[(usize, char, Vec<(usize, String, (usize, usize))>)],
    groups: usize,
    n_stack: usize,
    polys: usize,
) -> Result<(PreparedShape, usize), String> {
    let [(g, class, tables)] = stacks else {
        return Err(format!(
            "route 2: {} prepared stacks, one is admitted",
            stacks.len()
        ));
    };
    if *g + 1 != groups || *class != 'P' {
        return Err(format!(
            "route 2: the prepared stack is in group {g} (class {class}), not the last group's page class"
        ));
    }
    let Some(((0, decode_kind, decode), pages)) = tables
        .split_first()
        .map(|(d, rest)| ((d.0, d.1.as_str(), d.2), rest))
    else {
        return Err("route 2: the prepared stack does not start with DECODE at position 0".into());
    };
    if decode_kind != "DECODE" {
        return Err(format!(
            "route 2: the prepared stack starts with {decode_kind}, not DECODE"
        ));
    }
    let first = pages.first().map_or(0, |p| p.0);
    let page = pages.first().map_or((0, 0), |p| p.2);
    for (i, (pos, kind, shape)) in pages.iter().enumerate() {
        if kind != "PAGE_W" {
            return Err(format!("route 2: a prepared {kind} after DECODE"));
        }
        if *pos != first + i {
            return Err("route 2: the prepared pages are not contiguous in the page group".into());
        }
        if *shape != page {
            return Err("route 2: prepared pages of two shapes".into());
        }
    }
    Ok((
        PreparedShape {
            decode,
            pages: pages.len(),
            page,
            n_stack,
            polys,
        },
        first,
    ))
}

/// D-ROUTE2-OPENINGS piece 9: the entry's prepared-stack constants, entry data built offline with
/// the catalog from the release ELF ([`prepared_entry_of`]): the admitted shape and the stack's
/// round-0 roots in tree order. The tuple program emits these roots as digest constants (natively
/// the leaf's `p.roots`), so the program id commits to them; the verifier admits a statement only
/// when the prepared stack it derives itself, from the ELF it holds and the admitted statement
/// (DECODE from the ELF's text, the dense pages from its pinned page configs), is this one
/// ([`check_prepared_entry`]). A height or a shape alone never selects the roots: two inputs with
/// the same prepared shape have different roots (review R-ROUTE2-8C-R2, piece 9).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreparedEntry {
    pub shape: PreparedShape,
    pub roots: Vec<multilinear::whir_commit::Commitment>,
}

/// A test-only deviation of [`check_prepared_entry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum PreparedKeyMutation {
    Honest,
    /// The entry selected by its shape (heights) alone: the roots are not compared.
    HeightOnly,
}

/// The statement's prepared stacks as [`check_prepared_stacks`] takes them, from a derived plan's
/// stacks (`(group, tables (slot, AIR, prefix), vars)`) and the admitted frame; with the stack's
/// layout's `n_stack` and polynomial count (one stack, else zero: the shape check refuses).
#[allow(clippy::type_complexity)]
pub(crate) fn prepared_rows(
    frame: &crate::block_whir::BlockFrame,
    stacks: &[(
        usize,
        &[(usize, usize, usize)],
        &[usize],
        &multilinear::stacking::StackedLayout,
    )],
) -> Result<
    (
        Vec<(usize, char, Vec<(usize, String, (usize, usize))>)>,
        usize,
        usize,
    ),
    String,
> {
    let classes: Vec<char> = crate::block_whir::slot_plan::slot_schedule(frame)?
        .classes
        .chars()
        .collect();
    let refs = frame.airs.air_refs();
    let rows = stacks
        .iter()
        .map(|&(group, tables, vars, _)| {
            (
                group,
                classes.get(group).copied().unwrap_or('?'),
                tables
                    .iter()
                    .zip(vars)
                    .map(|(&(slot, air, n), &v)| {
                        (
                            slot,
                            crate::block_whir::slot_plan::kind_of(refs[air].name()),
                            (n, v),
                        )
                    })
                    .collect(),
            )
        })
        .collect();
    let (n_stack, polys) = match stacks {
        [(_, _, _, layout)] => (layout.n_stack(), layout.num_polys()),
        _ => (0, 0),
    };
    Ok((rows, n_stack, polys))
}

/// Offline (the catalog build, C1): the entry's prepared constants from the release ELF's derived
/// stack (`roots` the derived round-0 roots, in tree order).
#[allow(clippy::type_complexity)]
pub(crate) fn prepared_entry_of(
    frame: &crate::block_whir::BlockFrame,
    stacks: &[(
        usize,
        &[(usize, usize, usize)],
        &[usize],
        &multilinear::stacking::StackedLayout,
    )],
    roots: &[multilinear::whir_commit::Commitment],
) -> Result<PreparedEntry, String> {
    let (rows, n_stack, polys) = prepared_rows(frame, stacks)?;
    let (shape, _) = check_prepared_stacks(&rows, frame.sizes.len(), n_stack, polys)?;
    Ok(PreparedEntry {
        shape,
        roots: roots.to_vec(),
    })
}

/// ★ Admission (piece 9): the verifier's own prepared stack (derived from the ELF it holds and the
/// admitted statement, never read from a proof) must be the entry's: the admitted shape
/// ([`check_prepared_stacks`]) equal to the entry's, and the derived roots equal to the entry's,
/// in order. Returns the first dense page's position in the page group (the one prepared datum
/// the tuple program reads as a cell). A named refusal otherwise.
#[allow(clippy::type_complexity)]
pub(crate) fn check_prepared_entry(
    entry: &PreparedEntry,
    frame: &crate::block_whir::BlockFrame,
    stacks: &[(
        usize,
        &[(usize, usize, usize)],
        &[usize],
        &multilinear::stacking::StackedLayout,
    )],
    derived_roots: &[multilinear::whir_commit::Commitment],
    mutation: PreparedKeyMutation,
) -> Result<usize, String> {
    let (rows, n_stack, polys) = prepared_rows(frame, stacks)?;
    let (shape, first) = check_prepared_stacks(&rows, frame.sizes.len(), n_stack, polys)?;
    if shape != entry.shape {
        return Err(format!(
            "route 2: the statement's prepared stack {shape:?} is not the entry's {:?}",
            entry.shape
        ));
    }
    if mutation == PreparedKeyMutation::HeightOnly {
        return Ok(first);
    }
    if derived_roots.len() != entry.roots.len() {
        return Err(format!(
            "route 2: the derived prepared stack has {} roots, the entry {}",
            derived_roots.len(),
            entry.roots.len()
        ));
    }
    if let Some(i) = derived_roots
        .iter()
        .zip(&entry.roots)
        .position(|(d, e)| d != e)
    {
        return Err(format!(
            "route 2: prepared root {i} derived from the ELF is not the entry's"
        ));
    }
    Ok(first)
}

/// A test-only deviation of [`emit_prepared_gather`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum PreparedMutation {
    Honest,
    /// The pages gathered in reverse slot order.
    PagesReversed,
    /// DECODE's ordinal not asserted zero (read wherever the record says).
    DecodeAnywhere,
}

/// D-ROUTE2-OPENINGS piece 9 (the prepared stack's values): natively the page group's prepared
/// opening follows the carried chain on the SAME fork and appends each prepared table's prefix
/// (its first `n` columns at its claim point) in prepared layout order: DECODE, then the dense
/// pages in member order (`whir_block::emit_leaf_group`, `p.tables`), then draws `γ` (no `γ′`:
/// prepared roots carry no answers). Route 2 admits one prepared shape (MEASURED on the 51
/// release statements, `route2_prepared_roots_census`: one root list, DECODE `5 x 2^21` at member
/// position 0 and 52 PAGE_W `5 x 2^15`, the page group's PAGE_W members exactly the prepared
/// pages), so the count, the heights and the roots are entry constants, and because
/// `slot_schedule` assigns a kind's slots by walking the members in order, the k-th prepared page
/// is the k-th PAGE_W slot. Here: DECODE's slot is present at ordinal 0, every page slot is
/// present, and the values are the stream table's reads at each slot's ordinal (the same cells
/// the partition walk checked, [`emit_member_partition`]); the caller hands them to the native
/// stacked verifier with the constant layout and roots.
pub(crate) fn emit_prepared_gather(
    b: &mut LfmBuilder,
    table: &StreamTable,
    decode: &MemberOpenCells,
    decode_prefix: usize,
    pages: &[&MemberOpenCells],
    page_prefix: usize,
    mutation: PreparedMutation,
) -> Vec<Ext> {
    let one = b.felt_const(FE::one());
    b.assert_eq(decode.present, one);
    if mutation != PreparedMutation::DecodeAnywhere {
        let zero = b.felt_const(FE::zero());
        b.assert_eq(decode.ord0, zero);
    }
    let mut values = emit_member_columns(b, table, decode.present, decode.ord0, decode_prefix);
    let order: Vec<&&MemberOpenCells> = if mutation == PreparedMutation::PagesReversed {
        pages.iter().rev().collect()
    } else {
        pages.iter().collect()
    };
    for page in order {
        b.assert_eq(page.present, one);
        values.extend(emit_member_columns(
            b,
            table,
            page.present,
            page.ord0,
            page_prefix,
        ));
    }
    values
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod prepared_gather_tests {
    use super::successor_tests::{builder, ext, publics};
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::word::{LfmWord, base_word, ext_word};

    /// A page group's slots: DECODE (width 7, prefix 5), two other kinds (widths 4, 3) and four
    /// PAGE_W (width 6, prefix 5). Member order: DECODE, then the other kind of width 4, then the
    /// pages from position `k0` on, then the last kind.
    const W_DECODE: usize = 7;
    const W_PAGE: usize = 6;
    const PAGES: usize = 4;
    const PREFIX: usize = 5;
    const OTHER: [usize; 2] = [4, 3];

    /// Member order as (kind, width): DECODE, OTHER[0] `k0 - 1` times... here k0 = 2 or 3.
    fn members(k0: usize) -> Vec<(char, usize)> {
        let mut v = vec![('D', W_DECODE)];
        v.extend(std::iter::repeat_n(('A', OTHER[0]), k0 - 1));
        v.extend(std::iter::repeat_n(('P', W_PAGE), PAGES));
        v.push(('B', OTHER[1]));
        v
    }

    /// Arena: DECODE's (present, ord0), each page's (present, ord0), the stream (capacity 64:
    /// member-ordered columns, zeros after). Publishes the gathered values, then the draw after
    /// absorbing them on a fork that first ran a carried prefix (or a fresh one).
    fn program(native: Option<usize>, fresh_fork: bool, mutation: PreparedMutation) -> LfmProgram {
        const CAPACITY: usize = 64;
        let mut b = builder();
        let arena = b.declare_arena((2 + 2 * PAGES + CAPACITY) as u32);
        let mut at = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(arena, at - 1)
        };
        let cell =
            |b: &mut LfmBuilder, felt: &mut dyn FnMut(&mut LfmBuilder) -> Felt| MemberOpenCells {
                present: felt(b),
                ord0: felt(b),
                pieces: Vec::new(),
            };
        let decode = cell(&mut b, &mut felt);
        let pages: Vec<MemberOpenCells> = (0..PAGES).map(|_| cell(&mut b, &mut felt)).collect();
        let stream: Vec<Ext> = (0..CAPACITY)
            .map(|k| b.hint_word(arena, (2 + 2 * PAGES + k) as u32).as_ext())
            .collect();
        let values = match native {
            None => {
                let table = emit_stream_table(&mut b, &stream);
                let refs: Vec<&MemberOpenCells> = pages.iter().collect();
                emit_prepared_gather(&mut b, &table, &decode, PREFIX, &refs, PREFIX, mutation)
            }
            // The native gather: each prepared table's first columns at its constant offset.
            Some(k0) => {
                let m = members(k0);
                let offset = |i: usize| m[..i].iter().map(|x| x.1).sum::<usize>();
                let mut v: Vec<Ext> = stream[..PREFIX].to_vec();
                for p in 0..PAGES {
                    let o = offset(k0 + p);
                    v.extend_from_slice(&stream[o..o + PREFIX]);
                }
                v
            }
        };
        let mut tr = if fresh_fork {
            WhirTranscript::for_builder(&mut b)
        } else {
            // The carried chain's end on the same fork: here a prefix and a draw.
            super::successor_tests::prefix(&mut b)
        };
        for v in &values {
            tr.absorb_ext(&mut b, *v);
            b.public(v.as_cell());
        }
        let gamma = tr.sample_ext(&mut b);
        b.public(gamma.as_cell());
        compile(b.finish())
    }

    fn arena(k0: usize, seed: u64) -> Vec<LfmWord> {
        let m = members(k0);
        let offset = |i: usize| m[..i].iter().map(|x| x.1).sum::<usize>();
        let mut out = vec![base_word(FE::one()), base_word(FE::zero())];
        for p in 0..PAGES {
            out.push(base_word(FE::one()));
            out.push(base_word(FE::from(offset(k0 + p) as u64)));
        }
        let live: usize = m.iter().map(|x| x.1).sum();
        for k in 0..64 {
            out.push(ext_word(&if k < live {
                ext(seed + k as u64)
            } else {
                FEE::zero()
            }));
        }
        out
    }

    /// ★ Piece 9 (prepared gather): ONE program gathers DECODE's prefix at ordinal 0 and each
    /// page's prefix at its slot's ordinal (pages from a data position k0 = 2, 3) and equals the
    /// native gather (constant offsets) and its absorb and draw on the same fork. Refused: DECODE
    /// absent or at a nonzero ordinal, a page absent. Mutants: PagesReversed and DecodeAnywhere
    /// (with DECODE's record moved) each execute and move the values; PreparedFreshFork (the
    /// absorb on a fresh fork) moves `γ`.
    #[test]
    fn the_prepared_gather_is_the_native_gather() {
        let honest = program(None, false, PreparedMutation::Honest);
        let reversed = program(None, false, PreparedMutation::PagesReversed);
        let anywhere = program(None, false, PreparedMutation::DecodeAnywhere);
        let fresh = program(None, true, PreparedMutation::Honest);
        for k0 in [2usize, 3] {
            let a = arena(k0, 100 * k0 as u64);
            let want = publics(&program(Some(k0), false, PreparedMutation::Honest), &a).unwrap();
            let got = publics(&honest, &a).unwrap_or_else(|e| panic!("k0 {k0}: {e}"));
            assert_eq!(got, want, "k0 {k0}: the native gather");
            assert_ne!(publics(&reversed, &a).unwrap(), want, "PagesReversed");
            let fresh_got = publics(&fresh, &a).unwrap();
            assert_eq!(fresh_got[..fresh_got.len() - 1], want[..want.len() - 1]);
            assert_ne!(
                fresh_got.last(),
                want.last(),
                "PreparedFreshFork moves gamma"
            );
            // DECODE at a nonzero ordinal (its record moved onto the first other member).
            let mut bad = a.clone();
            bad[1] = base_word(FE::from(W_DECODE as u64));
            assert!(publics(&honest, &bad).is_err(), "k0 {k0}: DECODE not at 0");
            assert_ne!(publics(&anywhere, &bad).unwrap(), want, "DecodeAnywhere");
            for at in [0usize, 2] {
                let mut bad = a.clone();
                bad[at] = base_word(FE::zero());
                assert!(publics(&honest, &bad).is_err(), "k0 {k0}: absent at {at}");
            }
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod prepared_tests {
    use super::*;

    fn stack(
        first: usize,
        pages: usize,
    ) -> Vec<(usize, char, Vec<(usize, String, (usize, usize))>)> {
        let mut t = vec![(0, "DECODE".to_string(), (5, 21))];
        t.extend((0..pages).map(|i| (first + i, "PAGE_W".to_string(), (5, 15))));
        vec![(9, 'P', t)]
    }

    /// The admitted prepared stack and each named refusal.
    #[test]
    fn the_prepared_stack_is_admitted_by_shape() {
        let (shape, first) = check_prepared_stacks(&stack(12, 52), 10, 25, 1).expect("admitted");
        assert_eq!(
            (shape.pages, shape.decode, shape.page, first),
            (52, (5, 21), (5, 15), 12)
        );
        // The same shape at another offset: the same entry, another offset cell.
        let (other, first) = check_prepared_stacks(&stack(17, 52), 10, 25, 1).expect("admitted");
        assert_eq!((other, first), (shape.clone(), 17));
        let refuse = |s: Vec<(usize, char, Vec<(usize, String, (usize, usize))>)>,
                      groups: usize,
                      what: &str| {
            let e = check_prepared_stacks(&s, groups, 25, 1).expect_err(what);
            assert!(e.starts_with("route 2:"), "{what}: {e}");
        };
        refuse(Vec::new(), 10, "no stack");
        let mut two = stack(12, 3);
        two.push(two[0].clone());
        refuse(two, 10, "two stacks");
        refuse(stack(12, 3), 11, "not the last group");
        let mut c = stack(12, 3);
        c[0].1 = 'F';
        refuse(c, 10, "not P");
        let mut moved = stack(12, 3);
        moved[0].2[0].0 = 1;
        refuse(moved, 10, "DECODE not at 0");
        let mut gap = stack(12, 3);
        gap[0].2[2].0 += 1;
        refuse(gap, 10, "a gap");
        let mut odd = stack(12, 3);
        odd[0].2[3].2 = (5, 16);
        refuse(odd, 10, "two page shapes");
        let mut kind = stack(12, 3);
        kind[0].2[1].1 = "BITWISE".to_string();
        refuse(kind, 10, "a non-page table");
    }
}

/// D-ROUTE2-OPENINGS piece 1: one group's opening chain at stack height `h` and `t` live
/// polynomials, the native shape's constants (the oracle every bounded body is tested against):
/// [`super::whir_chain::ChainShape`] over the admitted frame's config, cut to a run of `t`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChainCase {
    pub h: usize,
    pub t: usize,
    /// `i = ⌈log₂ t⌉`: round 0's index messages after its `k0` data ones.
    pub index_vars: usize,
    pub schedule: Vec<usize>,
    pub domain_log: Vec<usize>,
    pub queries: Vec<usize>,
    pub caps: Vec<usize>,
    /// The final-polynomial round and the variables left after it.
    pub final_at: Option<(usize, usize)>,
}

impl ChainCase {
    /// The rounds that open a tree and check queries: round 0 through the final-polynomial round
    /// (every round without one).
    pub(crate) fn queried(&self) -> std::ops::Range<usize> {
        0..self.final_at.map_or(self.schedule.len(), |(r, _)| r + 1)
    }

    /// Round `r`'s query depth `d = D_r − k_r`.
    pub(crate) fn depth(&self, r: usize) -> usize {
        self.domain_log[r] - self.schedule[r]
    }

    /// Round `r`'s path siblings `d − c`.
    pub(crate) fn siblings(&self, r: usize) -> usize {
        self.depth(r) - self.caps[r]
    }
}

/// [`ChainCase`] at `(h, t)` under `config` (the frame's: the leaf's own chain config).
pub(crate) fn chain_case(
    config: &multilinear::whir_chain::ChainConfig,
    h: usize,
    t: usize,
) -> ChainCase {
    let shape = super::whir_chain::ChainShape::new(config, h);
    let run = if t > 1 { shape.run(t) } else { shape };
    ChainCase {
        h,
        t,
        index_vars: run.index_vars(),
        schedule: run.schedule.clone(),
        domain_log: run.domain_log.clone(),
        queries: run.round_queries.clone(),
        caps: run.caps.clone(),
        final_at: run.final_at,
    }
}

/// The stack cap the opening envelope is written for (the BLAKE3 base's).
pub(crate) const OPENING_STACK_CAP: usize = 27;
const SHORT_F_MIN_HEIGHT: usize = 15;
const REGULAR_F_MIN_HEIGHT: usize = 21;

/// D-ROUTE2-OPENINGS section 2: the admitted `(h, t)` of a group's carried opening, by class and
/// position (verifier constants of the entry; the lead's decision 12-12): full K, C, E pinned
/// at `(27, 4)`. The last K group is at 27 with 1–4 polynomials, W at 21–27 with 1–4,
/// and P at 26 or 27 with one. F adds single-polynomial openings at heights 15–20
/// to its regular heights of 21–27 with 1–4 polynomials. Returns the selector ranges.
pub(crate) fn opening_envelope(
    class: char,
    last_k: bool,
) -> Option<(
    std::ops::RangeInclusive<usize>,
    std::ops::RangeInclusive<usize>,
)> {
    Some(match (class, last_k) {
        ('K', true) => (27..=27, 1..=4),
        ('K' | 'C' | 'E', _) => (27..=27, 4..=4),
        ('F', _) => (SHORT_F_MIN_HEIGHT..=OPENING_STACK_CAP, 1..=4),
        ('W', _) => (21..=27, 1..=4),
        ('P', _) => (26..=27, 1..=1),
        _ => return None,
    })
}

/// Whether the descriptor can carry this opening. Short F groups are single-polynomial.
pub(crate) fn opening_allowed(class: char, last_k: bool, h: usize, t: usize) -> bool {
    opening_envelope(class, last_k).is_some_and(|(hs, ts)| hs.contains(&h) && ts.contains(&t))
        && (class != 'F' || h >= REGULAR_F_MIN_HEIGHT || t == 1)
}

/// Admission (host): every group's carried opening `(h, t)` (the native `global_layout` over its
/// tables' shapes at the format's stack cap) inside its class's envelope ([`opening_envelope`]);
/// returns them in group order. A named refusal otherwise ("route 2: group g (class c) opens 2^h
/// in t polynomials, outside the entry's envelope"), and for a format whose stack cap is not 27.
pub(crate) fn check_opening_shapes(
    frame: &crate::block_whir::BlockFrame,
) -> Result<Vec<(usize, usize)>, String> {
    let cap = frame.config.format.stack;
    if cap.get() != OPENING_STACK_CAP {
        return Err(format!(
            "route 2: a stack cap of {}, the openings' envelope is written for {OPENING_STACK_CAP}",
            cap.get()
        ));
    }
    let classes = crate::block_whir::slot_plan::frame_classes(frame);
    let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
    let mut out = Vec::with_capacity(frame.sizes.len());
    let mut at = 0usize;
    for (g, &size) in frame.sizes.iter().enumerate() {
        let shapes: Vec<(usize, usize)> = frame.order[at..at + size]
            .iter()
            .map(|&a| frame.shapes[a])
            .collect();
        at += size;
        let layout = stark::multilinear_table::global_layout(&shapes, cap)
            .map_err(|e| format!("route 2: group {g}: layout {e:?}"))?;
        let (h, t) = (layout.n_stack(), layout.num_polys());
        let class = classes[g].ok_or_else(|| format!("route 2: group {g}: no class"))?;
        let ok = opening_allowed(class, Some(g) == last_k, h, t);
        if !ok {
            return Err(format!(
                "route 2: group {g} (class {class}) opens 2^{h} in {t} polynomials, outside the \
                 entry's envelope"
            ));
        }
        out.push((h, t));
    }
    Ok(out)
}

/// D6: a group of class `class` opens at a VARIABLE shape (its envelope admits more than one
/// `(h, t)`: every F and W, the P, the last K; full K, C and E are pinned at `(27, 4)`). The ONE
/// definition: [`opening_groups`], the leaf's and the packer's
/// [`super::whir_block::r2_variable_group`] and the descriptor's opening cells all call it.
pub(crate) fn is_variable_class(class: char, last_k: bool) -> bool {
    opening_envelope(class, last_k)
        .is_some_and(|(hs, ts)| hs.start() != hs.end() || ts.start() != ts.end())
}

/// The groups whose opening `(h, t)` is data, in group order, with their envelopes: the last K,
/// every F and W, and the P (full K, C and E are pinned at `(27, 4)` and carry no record).
#[allow(clippy::type_complexity)]
pub(crate) fn opening_groups(
    classes: &str,
) -> Vec<(
    usize,
    char,
    std::ops::RangeInclusive<usize>,
    std::ops::RangeInclusive<usize>,
)> {
    let last_k = crate::block_whir::slot_plan::last_k(classes);
    classes
        .chars()
        .enumerate()
        .filter_map(|(g, c)| {
            let (hs, ts) = opening_envelope(c, Some(g) == last_k)?;
            is_variable_class(c, Some(g) == last_k).then_some((g, c, hs, ts))
        })
        .collect()
}

/// The descriptor's opening record (D-ROUTE2-OPENINGS section 2): `h, t` for each group of
/// [`opening_groups`], in group order. `openings` is every group's `(h, t)` (the admitted
/// layout's); a pinned group must be at its pin. A named refusal otherwise.
pub(crate) fn opening_record(
    classes: &str,
    openings: &[(usize, usize)],
) -> Result<Vec<u64>, String> {
    if openings.len() != classes.len() {
        return Err(format!(
            "route 2: {} openings for {} groups",
            openings.len(),
            classes.len()
        ));
    }
    let last_k = crate::block_whir::slot_plan::last_k(classes);
    let mut out = Vec::new();
    for (g, (c, &(h, t))) in classes.chars().zip(openings).enumerate() {
        let (hs, ts) = opening_envelope(c, Some(g) == last_k)
            .ok_or_else(|| format!("route 2: group {g}: class {c} has no opening envelope"))?;
        if !opening_allowed(c, Some(g) == last_k, h, t) {
            return Err(format!(
                "route 2: group {g} (class {c}) opens 2^{h} in {t} polynomials, outside the \
                 entry's envelope"
            ));
        }
        if hs.start() != hs.end() || ts.start() != ts.end() {
            out.extend([h as u64, t as u64]);
        }
    }
    Ok(out)
}

/// One variable group's opening cells at level 1: `h` and `t` (the record's hashed cells) and
/// their one-hots over the envelope (`(value, cell)`), a polynomial in the cell (no hint):
/// `[x = v] = Π_{u ≠ v} (x − u)/(v − u)`, with `Π_u (x − u) = 0` asserted, so the one-hot is
/// boolean and sums to one exactly when the value is in the envelope; `index_vars` = `⌈log₂ t⌉`
/// from `t`'s one-hot.
#[derive(Clone, Debug)]
pub(crate) struct OpeningCells {
    pub group: usize,
    pub h: Felt,
    pub t: Felt,
    pub h_onehot: Vec<(usize, Felt)>,
    pub t_onehot: Vec<(usize, Felt)>,
    pub index_vars: Felt,
}

/// `x`'s one-hot over `values` (distinct), membership asserted.
pub(crate) fn emit_value_onehot(
    b: &mut LfmBuilder,
    x: Felt,
    values: &[usize],
) -> Vec<(usize, Felt)> {
    let mut all = b.felt_const(FE::one());
    for &u in values {
        let c = b.felt_const(FE::from(u as u64));
        let d = b.sub(x, c);
        all = b.mul(all, d);
    }
    let zero = b.felt_const(FE::zero());
    b.assert_eq(all, zero);
    values
        .iter()
        .map(|&v| {
            let mut num = b.felt_const(FE::one());
            let mut den = FE::one();
            for &u in values.iter().filter(|&&u| u != v) {
                let c = b.felt_const(FE::from(u as u64));
                let d = b.sub(x, c);
                num = b.mul(num, d);
                den *= FE::from(v as u64) - FE::from(u as u64);
            }
            let inv = b.felt_const(den.inv().expect("distinct values"));
            (v, b.mul(num, inv))
        })
        .collect()
}

/// Item 3 (review R-ROUTE2-CHAIN H1): the chain's `t` one-hot over `1..=`[`R0_MAX_POLYS`] from a
/// group's descriptor one-hot ([`OpeningCells::t_onehot`]), whose envelope can be narrower (P:
/// `t = 1`): a value outside the envelope is the constant zero (class (a): the envelope is the
/// entry's). The SAME cells drive the chain's every `t` selector.
pub(crate) fn chain_t_onehot(b: &mut LfmBuilder, t_onehot: &[(usize, Felt)]) -> Vec<(usize, Felt)> {
    assert!(
        t_onehot
            .iter()
            .all(|&(u, _)| (1..=R0_MAX_POLYS).contains(&u)),
        "route 2 chain: the descriptor's t envelope within 1..={R0_MAX_POLYS}"
    );
    let zero = b.felt_const(FE::zero());
    (1..=R0_MAX_POLYS)
        .map(|v| {
            t_onehot
                .iter()
                .find(|&&(u, _)| u == v)
                .copied()
                .unwrap_or((v, zero))
        })
        .collect()
}

/// The opening record's cells for `classes` from arena words `*at..` ([`opening_record`]'s
/// order); returns each variable group's cells and the words to hash.
pub(crate) fn emit_opening_cells(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    classes: &str,
) -> Result<(Vec<OpeningCells>, Vec<Felt>), String> {
    let mut hashed = Vec::new();
    let mut out = Vec::new();
    for (group, class, hs, ts) in opening_groups(classes) {
        let h = b.hint_felt(arena, *at);
        let t = b.hint_felt(arena, *at + 1);
        *at += 2;
        hashed.extend([h, t]);
        let h_onehot = emit_value_onehot(b, h, &hs.collect::<Vec<_>>());
        let t_onehot = emit_value_onehot(b, t, &ts.collect::<Vec<_>>());
        let zero = b.felt_const(FE::zero());
        if class == 'F' {
            let short = h_onehot
                .iter()
                .filter(|&&(height, _)| height < REGULAR_F_MIN_HEIGHT)
                .fold(zero, |acc, &(_, sel)| b.add(acc, sel));
            let one = b.felt_const(FE::one());
            let extra_polys = b.sub(t, one);
            let invalid = b.mul(short, extra_polys);
            b.assert_eq(invalid, zero);
        }
        let mut index_vars = zero;
        for &(v, cell) in &t_onehot {
            let i = (v.next_power_of_two().trailing_zeros()) as u64;
            if i > 0 {
                let c = b.felt_const(FE::from(i));
                index_vars = b.mul_add(cell, c, index_vars);
            }
        }
        out.push(OpeningCells {
            group,
            h,
            t,
            h_onehot,
            t_onehot,
            index_vars,
        });
    }
    Ok((out, hashed))
}

#[cfg(test)]
mod opening_record_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, word_as_base};

    /// The record's cells over a class string with every variable kind (last K, W, three F, P): one
    /// program publishes each group's h / t one-hots and index variables, which equal the
    /// indicators at every admitted (h, t); a value outside a group's envelope has no execution.
    #[test]
    fn the_opening_record_cells_are_one_hot_in_the_envelope() {
        let classes = "KKCWFFFP";
        let groups = opening_groups(classes);
        assert_eq!(
            groups.iter().map(|g| (g.0, g.1)).collect::<Vec<_>>(),
            vec![(1, 'K'), (3, 'W'), (4, 'F'), (5, 'F'), (6, 'F'), (7, 'P')],
            "KEY_VERSION 4: a W group's opening is data like an F's"
        );
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(2 * groups.len() as u32);
        let mut at = 0u32;
        let (cells, hashed) = emit_opening_cells(&mut b, arena, &mut at, classes).expect("cells");
        assert_eq!(hashed.len(), 2 * groups.len());
        for c in &cells {
            for (_, x) in c.h_onehot.iter().chain(&c.t_onehot) {
                b.public(x.as_cell());
            }
            b.public(c.index_vars.as_cell());
        }
        let program = compile(b.finish());
        let run = |record: &[(usize, usize)]| -> Result<Vec<u64>, String> {
            let words = record
                .iter()
                .flat_map(|&(h, t)| [h, t])
                .map(|v| base_word(FE::from(v as u64)))
                .collect();
            execute(&program, &[words])
                .map(|e| {
                    e.public_words
                        .iter()
                        .map(|(_, w)| word_as_base(w).expect("base").canonical())
                        .collect()
                })
                .map_err(|e| format!("{e:?}"))
        };
        let want = |record: &[(usize, usize)]| -> Vec<u64> {
            groups
                .iter()
                .zip(record)
                .flat_map(|((_, _, hs, ts), &(h, t))| {
                    hs.clone()
                        .map(move |v| u64::from(v == h))
                        .chain(ts.clone().map(move |v| u64::from(v == t)))
                        .chain([u64::from(t.next_power_of_two().trailing_zeros())])
                })
                .collect()
        };
        // One (h, t) per variable group: the last K, the W, three F, the P.
        for record in [
            [(27, 1), (22, 2), (15, 1), (27, 4), (20, 1), (26, 1)],
            [(27, 4), (27, 4), (27, 3), (23, 1), (27, 2), (27, 1)],
            [(27, 2), (21, 1), (25, 1), (22, 1), (24, 1), (27, 1)],
        ] {
            assert_eq!(run(&record).expect("admitted"), want(&record), "{record:?}");
        }
        for (k, bad) in [
            (0, (26, 1)),
            (0, (27, 5)),
            (1, (20, 1)),
            (1, (27, 5)),
            (2, (14, 1)),
            (2, (15, 2)),
            (2, (28, 1)),
            (2, (27, 0)),
            (5, (25, 1)),
            (5, (27, 2)),
        ] {
            let mut record = [(27, 1), (22, 2), (21, 1), (27, 4), (26, 1), (26, 1)];
            record[k] = bad;
            assert!(run(&record).is_err(), "group slot {k} at {bad:?}");
        }
        // The host record refuses the same.
        let all = [
            (27, 4),
            (27, 1),
            (27, 4),
            (27, 4),
            (21, 1),
            (27, 4),
            (26, 1),
            (26, 1),
        ];
        assert_eq!(opening_record(classes, &all).expect("record").len(), 12);
        let mut pinned = all;
        pinned[2] = (27, 3);
        assert!(
            opening_record(classes, &pinned).is_err(),
            "a pinned C at 3 polys"
        );
        let mut low = all;
        low[4] = (14, 1);
        assert!(
            opening_record(classes, &low).is_err(),
            "an F below the envelope"
        );
        low[4] = (19, 2);
        assert!(
            opening_record(classes, &low).is_err(),
            "short F needs one polynomial"
        );
    }
}

/// Base values a polynomial's round-0 block holds (`2^k0`, `k0` = 6) and the largest run.
pub(crate) const R0_BLOCK: usize = 64;
pub(crate) const R0_MAX_POLYS: usize = 4;

/// A test-only deviation of [`emit_round0_leaf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum LeafMutation {
    Honest,
    /// The joint arm starts from one midstate (t = 4's) whatever `t` is.
    OneMidstate,
    /// The singleton's first block without `CHUNK_START`.
    NoStart,
    /// The finals carry the interior flags (no `CHUNK_END | ROOT`).
    InteriorFinal,
    /// Dead blocks hashed as they stand (no zero select).
    DeadUnmasked,
}

/// The per-group part of [`emit_round0_leaf`] (once a group, not a query): `t`'s one-hot over
/// 1..=4, the live bits `[t > p]`, the zero word and the joint leaf's prefix selected by `t` among
/// the three constants: its BLAKE3 midstate (two words), or under BLAKE2b its 64 bytes as four lane
/// words (half the first block; the base hashes the prefix afresh).
pub(crate) struct Round0Setup {
    /// `[t = 1..=4]`.
    pub(crate) oh: Vec<Felt>,
    /// `[t > p]` for `p < 4`.
    pub(crate) live: Vec<Felt>,
    zero_word: super::builder::Cell,
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    joint_cv: [super::builder::Cell; 2],
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    joint_prefix: [super::builder::Cell; 4],
}

/// [`Round0Setup`] from `t`'s one-hot ([`OpeningCells::t_onehot`]).
pub(crate) fn emit_round0_setup(
    b: &mut LfmBuilder,
    t_onehot: &[(usize, Felt)],
    mutation: LeafMutation,
) -> Round0Setup {
    use super::builder::Cell;
    let oh: Vec<Felt> = (1..=R0_MAX_POLYS)
        .map(|t| {
            t_onehot
                .iter()
                .find(|(v, _)| *v == t)
                .map(|&(_, c)| c)
                .expect("t's one-hot over 1..=4")
        })
        .collect();
    // live_p = [t > p] = Σ_{t' > p} [t = t'].
    let live: Vec<Felt> = (0..R0_MAX_POLYS)
        .map(|p| {
            let mut acc = oh[p];
            for &c in &oh[p + 1..] {
                acc = b.add(acc, c);
            }
            acc
        })
        .collect();
    let zero = b.felt_const(FE::zero());
    let zero_word = b.pack_word([zero; 4]);
    let arm_t = |t: usize| {
        if mutation == LeafMutation::OneMidstate {
            4
        } else {
            t
        }
    };
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    {
        let mid: Vec<[Cell; 2]> = (2..=R0_MAX_POLYS)
            .map(|t| {
                let cv = crypto::merkle_tree::backends::blake3_joint::joint_leaf_midstate(
                    arm_t(t) as u64,
                    R0_BLOCK as u64,
                    8,
                );
                core::array::from_fn(|w| {
                    b.digest_const(core::array::from_fn(|l| FE::from(u64::from(cv[4 * w + l]))))
                        .as_cell()
                })
            })
            .collect();
        let joint_cv = pick_arm(b, &mid, &oh[1..]);
        Round0Setup {
            oh,
            live,
            zero_word,
            joint_cv,
        }
    }
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        // The joint prefix's 64 bytes (`whir_hash::joint_leaf`) as four words of `u32` lanes.
        let prefixes: Vec<[Cell; 4]> = (2..=R0_MAX_POLYS)
            .map(|t| {
                let p = crypto::merkle_tree::backends::blake3_joint::joint_leaf_prefix(
                    arm_t(t) as u64,
                    R0_BLOCK as u64,
                    8,
                );
                core::array::from_fn(|w| {
                    b.digest_const(core::array::from_fn(|l| {
                        let at = 16 * w + 4 * l;
                        FE::from(u64::from(u32::from_le_bytes(
                            p[at..at + 4].try_into().expect("four bytes"),
                        )))
                    }))
                    .as_cell()
                })
            })
            .collect();
        let joint_prefix = pick_arm(b, &prefixes, &oh[1..]);
        Round0Setup {
            oh,
            live,
            zero_word,
            joint_prefix,
        }
    }
}

/// `arms[j]` under the one-hot `bits[j]` (`bits[0]` unread: arm 0 is kept unless a later bit is
/// set). One SELECT a word a later arm.
fn pick_arm<const N: usize>(
    b: &mut LfmBuilder,
    arms: &[[super::builder::Cell; N]],
    bits: &[Felt],
) -> [super::builder::Cell; N] {
    use super::builder::Bit;
    assert_eq!(arms.len(), bits.len(), "a bit an arm");
    let mut x = arms[0];
    for (arm, &bit) in arms.iter().zip(bits).skip(1) {
        x = core::array::from_fn(|w| b.select(Bit(bit.addr()), x[w], arm[w]).0);
    }
    x
}

/// D-ROUTE2-OPENINGS piece 2: one round-0 leaf of a group whose live polynomial count `t` is a
/// cell (`t_onehot` over 1..=4, [`OpeningCells`]). `values` are `R0_MAX_POLYS · R0_BLOCK` base
/// felts, polynomial-major (block `p` = polynomial `p`'s 64 values at the query's coset); blocks
/// `p ≥ t` are dead. Natively the leaf is the singleton `Blake3Std(values)` (t = 1, 512 bytes,
/// `CHUNK_START` on the first block) or the joint `Blake3Std(prefix_t ‖ values)` (t ≥ 2,
/// `64 + 512t` bytes from the prefix's midstate, one never-ending chunk past 1,024 bytes).
///
/// Here (`setup` once a group, [`emit_round0_setup`]): each dead block's packed words are selected
/// to zero (and returned unpacked: the folds read the effective values); the first value block is
/// compressed twice (from the IV with `CHUNK_START`, and from the joint midstate the setup
/// selected by `t`, interior flags) and the CV selected by `[t = 1]`; blocks 2..32 are shared; at value blocks 8 / 16 / 24
/// the chain is also finalized (`CHUNK_END | ROOT`, `block_len` 64), and block 32 only finalized;
/// the digest is the final at block `8t`, selected by `t`'s one-hot. 36 compressions a leaf.
/// Returns the digest and the effective values.
pub(crate) fn emit_round0_leaf(
    b: &mut LfmBuilder,
    setup: &Round0Setup,
    values: &[Felt],
    mutation: LeafMutation,
) -> (super::edsl::WrapDigest, Vec<Felt>) {
    use super::builder::{Bit, Cell};
    assert_eq!(values.len(), R0_MAX_POLYS * R0_BLOCK, "four blocks of 64");
    let (oh, live, zero_word) = (setup.oh.as_slice(), setup.live.as_slice(), setup.zero_word);
    // Packed words, dead blocks selected to zero.
    let words: Vec<Cell> = values
        .chunks_exact(4)
        .enumerate()
        .map(|(k, lanes)| {
            let w = b.pack_word([lanes[0], lanes[1], lanes[2], lanes[3]]);
            let p = 4 * k / R0_BLOCK;
            if p == 0 || mutation == LeafMutation::DeadUnmasked {
                w
            } else {
                b.select(Bit(live[p].addr()), zero_word, w).0
            }
        })
        .collect();
    let effective: Vec<Felt> = words
        .iter()
        .enumerate()
        .flat_map(|(k, &w)| {
            if 4 * k / R0_BLOCK == 0 {
                values[4 * k..4 * k + 4].to_vec()
            } else {
                b.unpack(w).to_vec()
            }
        })
        .collect();
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    let digest = round0_leaf_b3(b, setup.joint_cv, oh, &words, mutation);
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    let digest = round0_leaf_b2(b, setup.joint_prefix, oh, &words, zero_word, mutation);
    (digest, effective)
}

/// [`emit_round0_leaf`]'s BLAKE3 hash over the packed (dead-zeroed) `words`.
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
fn round0_leaf_b3(
    b: &mut LfmBuilder,
    joint_cv: [super::builder::Cell; 2],
    oh: &[Felt],
    words: &[super::builder::Cell],
    mutation: LeafMutation,
) -> super::edsl::WrapDigest {
    use super::builder::{B3Block, B3Cv};
    use crypto::hash::blake3::chain::block_flags;
    const START: u8 = block_flags(0, 2) as u8;
    const INTERIOR: u8 = block_flags(1, 3) as u8;
    const FINAL: u8 = block_flags(1, 2) as u8;
    let block = |k: usize| B3Block::Felts([words[2 * k], words[2 * k + 1]]);
    let start = if mutation == LeafMutation::NoStart {
        INTERIOR
    } else {
        START
    };
    let single = b.b3_compress(B3Cv::Iv, block(0), 64, start);
    let joint = b.b3_compress(B3Cv::Words(joint_cv), block(0), 64, INTERIOR);
    let mut cv = pick_arm(b, &[joint, single], &[oh[0], oh[0]]);
    let fin = if mutation == LeafMutation::InteriorFinal {
        INTERIOR
    } else {
        FINAL
    };
    let mut finals = Vec::with_capacity(R0_MAX_POLYS);
    for k in 1..R0_MAX_POLYS * R0_BLOCK / 8 {
        let last = k + 1;
        if last.is_multiple_of(8) {
            finals.push(b.b3_compress(B3Cv::Words(cv), block(k), 64, fin));
        }
        if last < R0_MAX_POLYS * R0_BLOCK / 8 {
            cv = b.b3_compress(B3Cv::Words(cv), block(k), 64, INTERIOR);
        }
    }
    let d = pick_arm(b, &finals, oh);
    super::edsl::WrapDigest::from_pair(d[0], d[1])
}

/// [`emit_round0_leaf`]'s BLAKE2b hash over the packed (dead-zeroed) `words` (64 words, four felts
/// each), at the node width (`whir_hash`'s leaves under a BLAKE2b build):
///
/// - `t = 1`, the singleton `B2(values[..64])`: 512 bytes, four blocks from the IV (counters
///   128 .. 512, the last final);
/// - `t ≥ 2`, the joint `B2(prefix_t ‖ values[..64t])` (`whir_hash::joint_leaf`): the 64-byte
///   prefix is the first half of block 0, so block `j` holds felts `16j − 8 .. 16j + 8`; blocks
///   `0..16` chain with the interior counters `128(j + 1)` whatever `t` (the prefix's length is
///   the same at every `t`), and `t`'s final is block `4t` from the state after `4t` blocks, counter
///   `64 + 512t`: its live 64 bytes then felts of polynomial `t` (dead: zero, the message's
///   padding). 16 interior + 3 final + 4 singleton = 23 compressions a leaf, every counter a
///   program constant.
///
/// The digest is selected by `t`'s one-hot.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
fn round0_leaf_b2(
    b: &mut LfmBuilder,
    joint_prefix: [super::builder::Cell; 4],
    oh: &[Felt],
    words: &[super::builder::Cell],
    zero_word: super::builder::Cell,
    mutation: LeafMutation,
) -> super::edsl::WrapDigest {
    use super::builder::{B2Cv, B2Half, Cell};
    use super::edsl::{B2_OUTLEN, NODE_WORDS, b2_digest};
    const BLOCK: u64 = super::blake2b_lean::BLOCK_BYTES as u64;
    let outlen = B2_OUTLEN;
    let tail = outlen == 40;
    let word = |i: usize| words.get(i).copied().unwrap_or(zero_word);
    let felts = |i: usize| B2Half::Felts([word(i), word(i + 1)]);
    let node = |d: super::edsl::WrapDigest| -> [Cell; NODE_WORDS] {
        core::array::from_fn(|w| d.cells()[w])
    };
    let last = mutation != LeafMutation::InteriorFinal;
    // The singleton: polynomial 0's 16 words, four blocks of four.
    let mut cv = B2Cv::Iv;
    let mut single = None;
    for k in 0..4usize {
        let fin = k == 3;
        let o = b.b2_compress(
            outlen,
            cv,
            [felts(4 * k), felts(4 * k + 2)],
            BLOCK * (k as u64 + 1),
            fin && last,
            fin && tail,
            false,
        );
        if fin {
            single = Some(node(b2_digest(&o)));
        } else {
            cv = B2Cv::Words(o.words);
        }
    }
    // The joint chain: the prefix, then the values.
    let block = |j: usize| {
        if j == 0 {
            [B2Half::Lanes(joint_prefix), felts(0)]
        } else {
            [felts(4 * j - 2), felts(4 * j)]
        }
    };
    let mut finals = vec![single.expect("the singleton's final")];
    let mut cv = B2Cv::Iv;
    let blocks = R0_MAX_POLYS * R0_BLOCK / 16;
    for j in 0..=blocks {
        if j >= 8 && j.is_multiple_of(4) {
            // `t = j / 4`'s final: its 64 live bytes then the zero padding.
            let t = (j / 4) as u64;
            let o = b.b2_compress(
                outlen,
                cv,
                block(j),
                BLOCK / 2 + BLOCK * 4 * t,
                last,
                tail,
                false,
            );
            finals.push(node(b2_digest(&o)));
        }
        if j < blocks {
            let o = b.b2_compress(
                outlen,
                cv,
                block(j),
                BLOCK * (j as u64 + 1),
                false,
                false,
                false,
            );
            cv = B2Cv::Words(o.words);
        }
    }
    assert_eq!(finals.len(), R0_MAX_POLYS, "one digest a live count");
    let d = pick_arm(b, &finals, oh);
    super::edsl::WrapDigest::from_cells(&d)
}

/// Round 0's data messages (`k0`) and its most index messages.
pub(crate) const R0_DATA_MESSAGES: usize = 6;
pub(crate) const R0_INDEX_MESSAGES: usize = 2;

/// A test-only deviation of [`emit_index_sumcheck`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum IndexMutation {
    Honest,
    /// A dead index message advances the transcript (no state mux).
    DeadAdvances,
    /// A dead index message's values are not held at zero.
    NoDeadZero,
    /// `t = 3` renormalizes: its fourth coefficient kept.
    ThreeKeepsFourth,
}

/// Round 0's sumcheck at a counted index ([`emit_index_sumcheck`]): the data challenges, the
/// index challenges (the second's arm speculative unless `t ≥ 3`), the residual, and `e_p` for
/// `p < 4` (`eq(ρ, p)` for `p < t` in the native most-significant-bit-first order, `e_0 = 1` at
/// `t = 1`, zero past `t`).
pub(crate) struct IndexSumcheck {
    pub data: Vec<Ext>,
    pub rho: [Ext; R0_INDEX_MESSAGES],
    pub claim: Ext,
    pub eqs: [Ext; R0_MAX_POLYS],
}

/// D-ROUTE2-OPENINGS piece 3: round 0's sumcheck with `6 + i` messages, `i = ⌈log₂ t⌉` a cell
/// (`setup`'s one-hot). Natively each message absorbs its two extensions, draws one, and folds
/// the running claim (`emit_chain`); the run's `eq(ρ, p)` combine its blocks. Here the six data
/// messages are fixed; index message `j` (`j < 2`) is live iff `t > 2^j` (`[t ≥ 2]`, `[t ≥ 3]`):
/// it absorbs and draws from the post-squeeze state, and a dead one's state and claim are muxed
/// back (an exact no-op), its values held at zero (`(1 − live)·v = 0`). The `e_p` are selected
/// from the `i = 0, 1, 2` candidates by `t`'s one-hot. The transcript ends at the same cursor
/// in every case (each message absorbs 48 fresh bytes before its draw).
pub(crate) fn emit_index_sumcheck(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    claim: Ext,
    messages: &[Vec<Ext>],
    setup: &Round0Setup,
    mutation: IndexMutation,
) -> IndexSumcheck {
    use super::builder::Bit;
    use super::route2_counts::mux_squeezed_state;
    assert_eq!(
        messages.len(),
        R0_DATA_MESSAGES + R0_INDEX_MESSAGES,
        "8 message slots"
    );
    let one = b.ext_const(&FEE::one());
    let zero = b.ext_const(&FEE::zero());
    let mut claim = claim;
    let mut data = Vec::with_capacity(R0_DATA_MESSAGES);
    for values in &messages[..R0_DATA_MESSAGES] {
        assert_eq!(values.len(), 2, "two extensions a message");
        for &v in values {
            transcript.absorb_ext(b, v);
        }
        let c = transcript.sample_ext(b);
        claim = super::whir_poly::emit_sumcheck_round(b, claim, values, c);
        data.push(c);
    }
    let mut rho = [zero; R0_INDEX_MESSAGES];
    for (j, values) in messages[R0_DATA_MESSAGES..].iter().enumerate() {
        let live = setup.live[j + 1];
        if mutation != IndexMutation::NoDeadZero {
            let one_f = b.felt_const(FE::one());
            let dead = b.sub(one_f, live);
            for &v in values {
                let z = b.emul_base(v, dead);
                b.assert_eq_ext(z, zero);
            }
        }
        let before = transcript
            .squeezed_state()
            .expect("an index message starts post-squeeze");
        for &v in values {
            transcript.absorb_ext(b, v);
        }
        let c = transcript.sample_ext(b);
        let after = transcript.squeezed_state().expect("a draw squeezes");
        if mutation != IndexMutation::DeadAdvances {
            *transcript = WhirTranscript::from_squeezed_state(mux_squeezed_state(
                b,
                Bit(live.addr()),
                &before,
                &after,
            ));
        }
        let next = super::whir_poly::emit_sumcheck_round(b, claim, values, c);
        claim = Ext(b
            .select(Bit(live.addr()), claim.as_cell(), next.as_cell())
            .0
            .addr());
        rho[j] = c;
    }
    // e_p: i = 0 → [1, 0, 0, 0]; i = 1 → [1 − ρ0, ρ0, 0, 0]; i = 2 → eq((ρ0, ρ1), p) for p < t.
    let n0 = b.esub(one, rho[0]);
    let n1 = b.esub(one, rho[1]);
    let a = [n0, rho[0]];
    let bq = [
        b.emul(n0, n1),
        b.emul(n0, rho[1]),
        b.emul(rho[0], n1),
        b.emul(rho[0], rho[1]),
    ];
    let oh = &setup.oh;
    let two = b.add(oh[2], oh[3]);
    let fourth = if mutation == IndexMutation::ThreeKeepsFourth {
        two
    } else {
        oh[3]
    };
    let eqs: [Ext; R0_MAX_POLYS] = core::array::from_fn(|p| {
        let mut e = b.emul_base(bq[p], if p == 3 { fourth } else { two });
        if p < 2 {
            let x = b.emul_base(a[p], oh[1]);
            e = b.eadd(e, x);
        }
        if p == 0 {
            let x = b.emul_base(one, oh[0]);
            e = b.eadd(e, x);
        }
        e
    });
    IndexSumcheck {
        data,
        rho,
        claim,
        eqs,
    }
}

/// D-ROUTE2-OPENINGS piece 3b: a variable group's commit-time OOD entry at data `(h, t)`.
/// Natively ([`super::whir_block::emit_commit_ood_transcript`]) a fresh sponge absorbs
/// `COMMIT_OOD_LABEL ‖ label ‖ h ‖ t ‖ log_blowup ‖ fold_word` (five little-endian `u64`s) and the
/// group's root, draws `z₀` and refuses it inside the group's domain of `2^(h + log_blowup)`
/// points. Here `h` and `t` enter as runtime halves `[v, 0]` (their envelope bounds them far
/// below `2^32`), the refusal reads `z₀^(2^(h + log_blowup))` selected by `h`'s one-hot, and the
/// point is returned at `h_max` coordinates (`z₀^(2^j)`; entries past `h` unread by a consumer
/// that masks by `h`). Returns the point and the sponge.
#[allow(clippy::too_many_arguments)]
/// A group's commit-time label in level 1: a program constant (today's chains and tests), or the
/// descriptor's own LABEL cell (route 2's leaf: one program serves every split of a tuple; review
/// R-ROUTE2-PAIR-FMT F1 / F7). Absorbed as the native prefix's `label.to_le_bytes()`: a cell as
/// the runtime halves `[label, 0]` (the bound digest fixes it below 2^32).
#[derive(Clone, Copy, Debug)]
pub(crate) enum CommitLabel {
    Const(u64),
    Cell(Felt),
}

impl CommitLabel {
    /// `COMMIT_OOD_LABEL` then the label's eight bytes, into `tr`.
    pub(crate) fn absorb(self, b: &mut LfmBuilder, tr: &mut WhirTranscript) {
        match self {
            CommitLabel::Const(label) => {
                let mut head = stark::multilinear_block::COMMIT_OOD_LABEL.to_vec();
                head.extend_from_slice(
                    &super::builder::census_hook::absorbed_label(label).to_le_bytes(),
                );
                tr.absorb_const_bytes(&head);
            }
            CommitLabel::Cell(label) => {
                let zero = b.felt_const(FE::zero());
                tr.absorb_const_bytes(stark::multilinear_block::COMMIT_OOD_LABEL);
                tr.absorb_runtime_halves(&[label, zero]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_commit_ood_entry(
    b: &mut LfmBuilder,
    label: CommitLabel,
    h: Felt,
    h_onehot: &[(usize, Felt)],
    t: Felt,
    log_blowup: usize,
    fold_word: u64,
    root: super::edsl::WrapDigest,
) -> (Vec<Ext>, WhirTranscript) {
    let h_max = h_onehot.iter().map(|&(v, _)| v).max().expect("an envelope");
    let zero = b.felt_const(FE::zero());
    let mut tr = WhirTranscript::for_builder(b);
    label.absorb(b, &mut tr);
    tr.absorb_runtime_halves(&[h, zero, t, zero]);
    let mut tail = (log_blowup as u64).to_le_bytes().to_vec();
    tail.extend_from_slice(&fold_word.to_le_bytes());
    tr.absorb_const_bytes(&tail);
    tr.absorb_root(b, root);
    let z0 = tr.sample_ext(b);
    let mut powers = vec![z0];
    for j in 0..h_max + log_blowup {
        let sq = b.emul(powers[j], powers[j]);
        powers.push(sq);
    }
    let mut raised = b.ext_const(&FEE::zero());
    for &(v, bit) in h_onehot {
        let x = b.emul_base(powers[v + log_blowup], bit);
        raised = b.eadd(raised, x);
    }
    let one = b.ext_const(&FEE::one());
    super::whir_chain::emit_require_out_of_domain(b, raised, one);
    powers.truncate(h_max);
    (powers, tr)
}

/// The commit answers' share of a carried opening's claim at data `t`: natively, right after
/// `γ`, `γ′` is drawn with no absorb and polynomial `p`'s answer weighs `γ′^(p+1)`, for `p < t`.
/// Here the answers sit in `R0_MAX_POLYS` slots, a dead slot's held at zero (`(1 − [t > p])·a =
/// 0`) and weighed by `[t > p]`. Returns `(γ′, Σ_p [t > p]·γ′^(p+1)·a_p)`.
pub(crate) fn emit_answer_share(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    answers: &[Ext],
    setup: &Round0Setup,
) -> (Ext, Ext) {
    assert_eq!(answers.len(), R0_MAX_POLYS, "an answer slot a polynomial");
    let g = transcript.sample_ext(b);
    let zero = b.ext_const(&FEE::zero());
    let one_f = b.felt_const(FE::one());
    let mut scale = g;
    let mut acc = zero;
    for (p, &a) in answers.iter().enumerate() {
        let live = setup.live[p];
        let dead = b.sub(one_f, live);
        let z = b.emul_base(a, dead);
        b.assert_eq_ext(z, zero);
        let w = b.emul_base(scale, live);
        acc = b.emul_add(w, a, acc);
        if p + 1 < R0_MAX_POLYS {
            scale = b.emul(scale, g);
        }
    }
    (g, acc)
}

/// Round 0's most query depth (`h = 27`: `d = 22`), its cap height and its path slots.
pub(crate) const R0_MAX_DEPTH: usize = 22;
pub(crate) const R0_CAP: usize = 8;
pub(crate) const R0_PATH_SLOTS: usize = R0_MAX_DEPTH - R0_CAP;

/// A test-only deviation of [`emit_r0_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum PathMutation {
    Honest,
    /// Every slot walked (no identity steps).
    NoIdentity,
    /// The walk reads the low-first bits (`q[s]`) instead of the reversed (`q[21 − s]`).
    LowFirst,
}

/// D-ROUTE2-OPENINGS piece 4 (round 0): a query's path from its leaf to round 0's cap when the
/// depth `d = h − 5` is data (selected by the opening height). Natively ([`super::merkle_cap::CapCells::
/// verify_path`] at `walk_bits` reversed, coset order) the walk takes `d − 8` levels with bits
/// `q[d − 1] … q[8]` and the cap index is `q[7] … q[0]` (low first). Here the siblings sit
/// right-aligned in `14` slots: slot `s` uses the raw bit `q[21 − s]` at every depth, the first
/// `22 − d` slots are identity steps (live iff `h ≥ 27 − s`): their
/// sibling is selected to zero and their parent computed but not taken. `raw_bits` are the query
/// candidate's low 22 bits, low first (bits at or above `d` only reach identity steps).
/// The per-group part of [`emit_r0_path`]: each slot's live bit (`None` where every admitted
/// depth walks it) and the zero word.
pub(crate) struct R0PathSetup {
    live: Vec<Option<Felt>>,
    zero_word: super::builder::Cell,
}

/// [`R0PathSetup`] from `h`'s one-hot: slot `s` is live iff `h ≥ 27 − s`.
pub(crate) fn emit_r0_path_setup(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    mutation: PathMutation,
) -> R0PathSetup {
    let zero = b.felt_const(FE::zero());
    let zero_word = b.pack_word([zero; 4]);
    let min_height = h_onehot
        .iter()
        .map(|&(h, _)| h)
        .min()
        .expect("an admitted height");
    let live = (0..R0_PATH_SLOTS)
        .map(|s| {
            (mutation != PathMutation::NoIdentity && s + min_height < OPENING_STACK_CAP).then(
                || {
                    let mut acc = zero;
                    for &(h, c) in h_onehot {
                        if h + s >= OPENING_STACK_CAP {
                            acc = b.add(acc, c);
                        }
                    }
                    acc
                },
            )
        })
        .collect();
    R0PathSetup { live, zero_word }
}

pub(crate) fn emit_r0_path(
    b: &mut LfmBuilder,
    leaf: super::edsl::WrapDigest,
    raw_bits: &[super::builder::Bit],
    siblings: &[super::edsl::WrapDigest],
    setup: &R0PathSetup,
    cap: &super::merkle_cap::CapCells,
    mutation: PathMutation,
) {
    use super::builder::Bit;
    assert_eq!(raw_bits.len(), R0_MAX_DEPTH, "22 raw bits");
    assert_eq!(siblings.len(), R0_PATH_SLOTS, "14 sibling slots");
    assert_eq!(cap.height(), R0_CAP, "round 0's cap of 2^8");
    let zero_word = setup.zero_word;
    let mut cur = leaf;
    for (s, sib) in siblings.iter().enumerate() {
        let bit = if mutation == PathMutation::LowFirst {
            raw_bits[s]
        } else {
            raw_bits[R0_MAX_DEPTH - 1 - s]
        };
        let live = setup.live[s];
        let sib = match live {
            Some(l) => select_digest(b, Bit(l.addr()), &vec![zero_word; sib.len()], sib),
            None => *sib,
        };
        let parent = super::edsl::wrap_merkle_walk(b, cur, &[bit], &[sib]);
        cur = match live {
            Some(l) => select_digest(b, Bit(l.addr()), &cur, &parent),
            None => parent,
        };
    }
    let top: Vec<Bit> = (0..R0_CAP).rev().map(|j| raw_bits[j]).collect();
    cap.verify_walked(b, cur, &top);
}

/// The cap height of every successor / final site of an admitted chain at 128 bits:
/// `c = min(8, d, ⌈log₂ Q⌉)` with `Q` 57 / 46 / 39 (piece 1's oracle asserts it per site). The
/// program reads each site's height off the admitted cases ([`site_cap`]): at 160 bits round 1's
/// is 7 (`Q₁ = 74`), so no emission reads this constant; the 128-bit tests do.
pub(crate) const SITE_CAP: usize = 6;

/// The cap height of a site's tree, the native `ChainShape::caps` at the round `round_of` names,
/// over every admitted case where the site is live: one height a site, a program constant (caps
/// `[8, 6, 6, 6]` at 128 bits, `[8, 7, 6, 6]` at 160 for `Q = [294, 74, 59, 49]`). Panics at
/// emission when the admitted cases disagree (a site whose cap varies with `h` is not built).
pub(crate) fn site_cap(
    cases: &[(usize, ChainCase)],
    round_of: impl Fn(&ChainCase) -> Option<usize>,
) -> usize {
    let mut caps = cases
        .iter()
        .filter_map(|(_, c)| round_of(c).and_then(|r| c.caps.get(r).copied()));
    let cap = caps.next().expect("a site live at some admitted case");
    assert!(
        caps.all(|x| x == cap),
        "route 2: a site's cap height varies with h"
    );
    cap
}

/// `bit ? y : x` on every cell of two digests of one width: one `Select` a word (two at 32-byte
/// nodes, three under `blake2b-320`, the tail word's padding lanes with it).
pub(crate) fn select_digest(
    b: &mut LfmBuilder,
    bit: super::builder::Bit,
    x: &[super::builder::Cell],
    y: &[super::builder::Cell],
) -> super::edsl::WrapDigest {
    assert_eq!(x.len(), y.len(), "two digests of one width");
    let cells: Vec<super::builder::Cell> = x
        .iter()
        .zip(y)
        .map(|(&l, &r)| b.select(bit, l, r).0)
        .collect();
    super::edsl::WrapDigest::from_cells(&cells)
}

/// A queried round after round 0 of a group's chain (D-ROUTE2-OPENINGS section 2: "two always-live
/// successor bodies, one optional successor body, one shared final body").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// Round 1 where it opens a successor tree.
    First,
    /// Round 2 where the final round is 3 (inert where the final round is 2).
    Optional,
    /// The final-polynomial round (1, 2 or 3 by `h`).
    Final,
}

impl ChainCase {
    /// The round a [`Site`] opens at this case (`None`: the site is inert here).
    pub(crate) fn site_round(&self, site: Site) -> Option<usize> {
        let (fr, _) = self.final_at?;
        match site {
            Site::First => (fr > 1).then_some(1),
            Site::Optional => (fr == 3).then_some(2),
            Site::Final => Some(fr),
        }
    }
}

/// A test-only deviation of [`emit_site_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum SitePathMutation {
    Honest,
    /// The walked digest taken at the deepest admitted checkpoint whatever the depth.
    LastCheckpoint,
    /// The cap index from the deepest admitted depth's window whatever the depth.
    FixedWindow,
    /// An inert site's cap check not gated.
    Ungated,
}

/// The per-group part of [`emit_site_path`] (once a site, not a query): the selector of each
/// admitted path length `p = d − 6`, each slot's live bit (`None` where every admitted case walks
/// it), each raw bit's cap-index coefficient, the site's activity (`None` when live at every
/// admitted height) and the zero word.
pub(crate) struct SitePathSetup {
    cases: Vec<(usize, Felt)>,
    live: Vec<Option<Felt>>,
    coef: Vec<Option<Felt>>,
    active: Option<Felt>,
    zero_word: super::builder::Cell,
    /// The site's cap height `c` ([`site_cap`]).
    cap: usize,
}

/// [`SitePathSetup`] from `h`'s one-hot, the site's query depth at each admitted `h`
/// (`depth_at(h)`, `None` where the site is inert) and its cap height `c` ([`site_cap`]: 6 at
/// 128 bits; round 1's 7 at 160). `sel_p = Σ_{h: d(h) = p + c} [h]`; slot `s` is live iff `p > s`
/// (`Σ_{p > s} sel_p`); bit `i`'s coefficient is `Σ_p sel_p·[p ≤ i < p + c]·2^(i − p)`, so
/// `Σ_i q[i]·coef_i` is the native cap index `q[p..p + c]` (low first) at the selected depth and
/// is below `2^c` by construction.
pub(crate) fn emit_site_path_setup(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    depth_at: impl Fn(usize) -> Option<usize>,
    cap: usize,
    mutation: SitePathMutation,
) -> SitePathSetup {
    let zero = b.felt_const(FE::zero());
    let zero_word = b.pack_word([zero; 4]);
    let mut by_p: std::collections::BTreeMap<usize, Vec<Felt>> = Default::default();
    let mut always = true;
    for &(h, c) in h_onehot {
        match depth_at(h) {
            Some(d) => by_p.entry(d - cap).or_default().push(c),
            None => always = false,
        }
    }
    assert!(!by_p.is_empty(), "a site live at some admitted height");
    let cases: Vec<(usize, Felt)> = by_p
        .into_iter()
        .map(|(p, cs)| {
            let sel = cs[1..].iter().fold(cs[0], |acc, &c| b.add(acc, c));
            (p, sel)
        })
        .collect();
    let pmin = cases[0].0;
    let pmax = cases[cases.len() - 1].0;
    let live = (0..pmax)
        .map(|s| {
            (!always || s >= pmin).then(|| {
                let mut acc = zero;
                for &(p, sel) in &cases {
                    if p > s {
                        acc = b.add(acc, sel);
                    }
                }
                acc
            })
        })
        .collect();
    let one = b.felt_const(FE::one());
    let coef = (0..pmax + cap)
        .map(|i| {
            let mut acc: Option<Felt> = None;
            for &(p, sel) in &cases {
                let sel = if mutation == SitePathMutation::FixedWindow {
                    if p != pmax {
                        continue;
                    }
                    one
                } else {
                    sel
                };
                if (p..p + cap).contains(&i) {
                    let w = b.felt_const(FE::from(1u64 << (i - p)));
                    acc = Some(match acc {
                        None => b.mul(sel, w),
                        Some(a) => b.mul_add(sel, w, a),
                    });
                }
            }
            acc
        })
        .collect();
    let active = (!always).then(|| {
        cases[1..]
            .iter()
            .fold(cases[0].1, |acc, &(_, sel)| b.add(acc, sel))
    });
    SitePathSetup {
        cases,
        live,
        coef,
        active,
        zero_word,
        cap,
    }
}

/// D-ROUTE2-OPENINGS piece 4b: a query's path at a successor / final site whose depth `d` is data.
/// Natively ([`super::merkle_cap::CapCells::verify_path`] at the query's bits, low first) the walk
/// takes `p = d − 6` levels with bits `q[0] … q[p − 1]` and the cap index is `q[p] … q[p + 5]`.
/// Here the siblings sit LEFT-aligned in `p_max` slots (slot `s` uses `q[s]` at every depth), a
/// speculative slot's sibling is selected to zero where dead, every prefix digest is computed and
/// the walked digest is the one at the checkpoint `p` (selected by the setup's one-hot). The cap
/// index is `Σ_i q[i]·coef_i` ([`emit_site_path_setup`]). `raw_bits` are the candidate's low
/// `p_max + 6` bits (bits at or above `d` reach only dead slots and zero coefficients). An inert
/// site (activity zero) checks nothing.
pub(crate) fn emit_site_path(
    b: &mut LfmBuilder,
    leaf: super::edsl::WrapDigest,
    raw_bits: &[super::builder::Bit],
    siblings: &[super::edsl::WrapDigest],
    setup: &SitePathSetup,
    cap: &super::merkle_cap::CapCells,
    mutation: SitePathMutation,
) {
    emit_site_path_gated(b, leaf, raw_bits, siblings, setup, cap, None, mutation)
}

/// [`emit_site_path`] for a query that may itself be dead (the final round's draws past a live
/// `Q` of 39): its cap check gated by `query_live` as well as by the site's activity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_site_path_gated(
    b: &mut LfmBuilder,
    leaf: super::edsl::WrapDigest,
    raw_bits: &[super::builder::Bit],
    siblings: &[super::edsl::WrapDigest],
    setup: &SitePathSetup,
    cap: &super::merkle_cap::CapCells,
    query_live: Option<Felt>,
    mutation: SitePathMutation,
) {
    use super::builder::Bit;
    let pmax = setup.live.len();
    assert_eq!(
        siblings.len(),
        pmax,
        "one slot a level up to the deepest path"
    );
    assert_eq!(raw_bits.len(), pmax + setup.cap, "the deepest depth's bits");
    assert_eq!(cap.height(), setup.cap, "the site's cap height");
    let zero_word = setup.zero_word;
    let mut prefix = Vec::with_capacity(pmax + 1);
    prefix.push(leaf);
    let mut cur = leaf;
    for (s, sib) in siblings.iter().enumerate() {
        let sib = match setup.live[s] {
            Some(l) => select_digest(b, Bit(l.addr()), &vec![zero_word; sib.len()], sib),
            None => *sib,
        };
        cur = super::edsl::wrap_merkle_walk(b, cur, &[raw_bits[s]], &[sib]);
        prefix.push(cur);
    }
    let walked = if mutation == SitePathMutation::LastCheckpoint {
        prefix[pmax]
    } else {
        let (p0, _) = setup.cases[0];
        setup.cases[1..].iter().fold(prefix[p0], |acc, &(p, sel)| {
            select_digest(b, Bit(sel.addr()), &acc, &prefix[p])
        })
    };
    let mut index: Option<Felt> = None;
    for (bit, coef) in raw_bits.iter().zip(&setup.coef) {
        if let Some(c) = coef {
            index = Some(match index {
                None => b.mul(bit.as_felt(), *c),
                Some(a) => b.mul_add(bit.as_felt(), *c, a),
            });
        }
    }
    let index = index.expect("a cap index");
    let gate = match (setup.active, query_live, mutation) {
        (_, _, SitePathMutation::Ungated) => None,
        (Some(a), Some(q), _) => Some(Bit(b.mul(a, q).addr())),
        (Some(g), None, _) | (None, Some(g), _) => Some(Bit(g.addr())),
        (None, None, _) => None,
    };
    cap.verify_walked_at(b, walked, index, gate);
}

/// A test-only deviation of [`emit_site_factors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum FactorMutation {
    Honest,
    /// Bits at or above `d` keep their power (no factor one above `d`).
    NoOneAbove,
    /// Every height takes the deepest admitted height's factors.
    DeepestOnly,
}

/// D-ROUTE2-OPENINGS piece 4b (domain factors): bit `i`'s factor of the point `ω_L^(±q)` at a
/// site whose depth is data, once a site (not a query): `1 + Σ_h [h]·(f_{h,i} − 1)` with
/// `f_{h,i} = ω_{L}^(±2^i)` for `i < d` and `1` at or above `d`, where `at(h) = (d, L)` (`None`:
/// the site is inert at `h`, every factor one there) and `ω_L` the native `Domain::new(L)`
/// generator. Natively the fold's point is `g_D^(−q)` (`whir_fold::emit_fold_coset_lean`, `L = D`,
/// inverse) and the shift claim's `ω^q` on the folded domain (`emit_shift_claims`, `L = d`,
/// forward); both over `q`'s low `d` bits. `width` raw bits.
pub(crate) fn emit_site_factors(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    at: impl Fn(usize) -> Option<(usize, usize)>,
    width: usize,
    inverse: bool,
    mutation: FactorMutation,
) -> Vec<Felt> {
    use multilinear::whir::Domain;
    let deepest = h_onehot
        .iter()
        .filter_map(|&(h, _)| at(h).map(|x| (h, x)))
        .max_by_key(|&(_, (d, _))| d)
        .expect("a live height");
    let one = b.felt_const(FE::one());
    let mut acc: Vec<Felt> = vec![one; width];
    for &(h, sel) in h_onehot {
        let Some((d, l)) = (if mutation == FactorMutation::DeepestOnly {
            at(h).map(|_| deepest.1)
        } else {
            at(h)
        }) else {
            continue;
        };
        let g = *Domain::<crate::tables::types::GoldilocksField>::new(l)
            .expect("a two-adic domain")
            .generator();
        let g = if inverse {
            g.inv().expect("a generator is nonzero")
        } else {
            g
        };
        for (i, slot) in acc.iter_mut().enumerate() {
            let f = if i < d || mutation == FactorMutation::NoOneAbove {
                g.pow(1u64 << i)
            } else {
                FE::one()
            };
            if f != FE::one() {
                let c = b.felt_const(f - FE::one());
                *slot = b.mul_add(sel, c, *slot);
            }
        }
    }
    acc
}

/// `Π_i (bit_i ? factor_i : 1)`: [`super::edsl::pow_bits`] over factor CELLS ([`emit_site_factors`])
/// at the same two rows a bit.
pub(crate) fn emit_point_at(
    b: &mut LfmBuilder,
    bits: &[super::builder::Bit],
    factors: &[Felt],
) -> Felt {
    assert_eq!(bits.len(), factors.len(), "one factor a raw bit");
    let one = b.felt_const(FE::one());
    let mut acc = one;
    for (bit, f) in bits.iter().zip(factors) {
        let (chosen, _) = b.select(*bit, one.as_cell(), f.as_cell());
        acc = b.mul(acc, Felt(chosen.0));
    }
    acc
}

/// D-ROUTE2-OPENINGS piece 5: the wires of a successor round (round 1, or the optional round 2)
/// at the site's widest shape: `k` sumcheck messages, the successor's root and cap, its OOD
/// answer, the query nonce, and per query the 16-extension block and `p_max` sibling slots.
pub(crate) struct SuccessorWires<'a> {
    pub sumcheck: &'a [Vec<Ext>],
    pub next_root: super::edsl::WrapDigest,
    pub next_cap: &'a [super::edsl::WrapDigest],
    pub y0: Ext,
    pub nonce: Felt,
    pub blocks: &'a [Vec<Ext>],
    pub siblings: &'a [Vec<super::edsl::WrapDigest>],
}

/// The per-group part of [`emit_successor_body`] (once a site): the path setup and the two
/// points' factors (piece 4b), the OOD exclusion's `(D_succ, [h])` and the widths.
pub(crate) struct SuccessorSetup {
    path: SitePathSetup,
    fx: Vec<Felt>,
    fy: Vec<Felt>,
    exclusion: Vec<(usize, Felt)>,
    max_succ: usize,
    pub(crate) max_vars: usize,
    width: usize,
    queries: usize,
    k: usize,
    grind: usize,
    /// The successor tree's cap height (round `r + 1`'s, [`site_cap`]).
    next_cap: usize,
}

/// A test-only deviation of [`emit_successor_body`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum SuccessorMutation {
    Honest,
    /// The OOD exclusion at the folded domain's log `d` instead of the successor's.
    FoldedExclusion,
    /// Every shift claim weighed by `γ` itself, not its powers.
    ShiftNoPowers,
    /// An inert body's grind not gated.
    UngatedGrind,
    /// An inert body's successor-cap root check not gated.
    UngatedCap,
    /// An inert body's speculative state carried on (no residual / transcript select).
    Unconditional,
    /// An inert body's draws not marked live (its OOD and shift weights are then nonzero).
    SamplerAlwaysLive,
}

/// [`SuccessorSetup`] for `site` from each admitted `(h, case)` (piece 1's oracle at the
/// frame's config) and `h`'s one-hot. Per live `h` at the site's round `r`: depth `d`, current
/// domain `D_r`, successor domain `D_{r+1}`, remaining variables `Σ_{j > r} k_j`; `k_r` and `Q_r`
/// are the same at every live `h` (asserted).
pub(crate) fn emit_successor_setup(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    cases: &[(usize, ChainCase)],
    site: Site,
    grind: usize,
    mutation: SuccessorMutation,
) -> SuccessorSetup {
    let at = |h: usize| {
        let (_, c) = cases.iter().find(|(x, _)| *x == h)?;
        let r = c.site_round(site)?;
        Some((c, r))
    };
    let mut k = None;
    let mut queries = None;
    let (mut width, mut max_succ, mut max_vars) = (0, 0, 0);
    for &(h, _) in h_onehot {
        if let Some((c, r)) = at(h) {
            assert!(
                *k.get_or_insert(c.schedule[r]) == c.schedule[r],
                "one k a site"
            );
            assert!(
                *queries.get_or_insert(c.queries[r]) == c.queries[r],
                "one Q a site"
            );
            width = width.max(c.depth(r));
            max_succ = max_succ.max(c.domain_log[r + 1]);
            max_vars = max_vars.max(c.schedule[r + 1..].iter().sum());
        }
    }
    let cap = site_cap(cases, |c| c.site_round(site));
    let next_cap = site_cap(cases, |c| c.site_round(site).map(|r| r + 1));
    let path = emit_site_path_setup(
        b,
        h_onehot,
        |h| at(h).map(|(c, r)| c.depth(r)),
        cap,
        SitePathMutation::Honest,
    );
    let fx = emit_site_factors(
        b,
        h_onehot,
        |h| at(h).map(|(c, r)| (c.depth(r), c.domain_log[r])),
        width,
        true,
        FactorMutation::Honest,
    );
    let fy = emit_site_factors(
        b,
        h_onehot,
        |h| at(h).map(|(c, r)| (c.depth(r), c.depth(r))),
        width,
        false,
        FactorMutation::Honest,
    );
    let exclusion = h_onehot
        .iter()
        .filter_map(|&(h, sel)| {
            at(h).map(|(c, r)| {
                let log = if mutation == SuccessorMutation::FoldedExclusion {
                    c.depth(r)
                } else {
                    c.domain_log[r + 1]
                };
                (log, sel)
            })
        })
        .collect();
    SuccessorSetup {
        path,
        fx,
        fy,
        exclusion,
        max_succ,
        max_vars,
        width,
        queries: queries.expect("a live site"),
        k: k.expect("a live site"),
        grind,
        next_cap,
    }
}

/// The OOD exclusion at a data successor domain: `z₀^(2^D_succ) ≠ 1` with `D_succ` selected by
/// `h` (`Σ_h [h]·z₀^(2^D_succ(h))`, an inert site gives `0 ≠ 1`). `powers` = `z₀^(2^j)` up to the
/// widest `D_succ`. Its own function so a test can hand it the `z₀` no transcript draws.
pub(crate) fn emit_ood_exclusion(
    b: &mut LfmBuilder,
    powers: &[Ext],
    exclusion: &[(usize, Felt)],
    one: Ext,
) {
    let zero = b.ext_const(&FEE::zero());
    let raised = exclusion.iter().fold(zero, |acc, &(log, sel)| {
        let t = b.emul_base(powers[log], sel);
        b.eadd(acc, t)
    });
    super::whir_chain::emit_require_out_of_domain(b, raised, one);
}

/// What a successor round hands on: its residual and sumcheck challenges, the OOD claim's
/// batching scalar and point (`z₀^(2^j)`, `max_vars` of them: only the first `Σ_{j>r} k_j` are
/// live), the successor's authenticated cap, each query's fold and each shift claim's
/// `(γ^(j+1), (y, y², …))` (`max_vars` powers, the same live prefix).
pub(crate) struct SuccessorOut {
    pub claim: Ext,
    pub alphas: Vec<Ext>,
    pub ood_gamma: Ext,
    pub ood_point: Vec<Ext>,
    pub next_cap: super::merkle_cap::CapCells,
    pub folds: Vec<Ext>,
    pub shift: Vec<(Ext, Vec<Felt>)>,
}

/// D-ROUTE2-OPENINGS piece 5: one successor round whose shape is data (`setup`'s `h`), the
/// native round body (`whir_chain::emit_chain` under the round form) with the same transcript
/// operations at every `h` (each query draws ONE candidate, its low `d` bits the native `q`):
/// `k` sumcheck messages; the successor root, `z₀`, its exclusion selected by `h`
/// ([`emit_ood_exclusion`]) and its squarings to the widest point; `y₀`, `γ`; the query grind;
/// the successor's cap; `Q` positions; per query the block's leaf, its path at the data depth
/// ([`emit_site_path`]) and its fold at `g_D^(−q)` ([`emit_site_factors`]); the shift `γ` and
/// each query's claim at `ω_d^q` and its squarings.
pub(crate) fn emit_successor_body(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    claim_in: Ext,
    w: &SuccessorWires<'_>,
    setup: &SuccessorSetup,
    current: &super::merkle_cap::CapCells,
    mutation: SuccessorMutation,
) -> SuccessorOut {
    use super::builder::Bit;
    use super::edsl::WrapDigest;
    use multilinear::whir::Domain;
    assert_eq!(w.sumcheck.len(), setup.k, "k sumcheck messages");
    assert_eq!(w.blocks.len(), setup.queries, "one block a query");
    assert_eq!(w.siblings.len(), setup.queries, "one path a query");
    // An inert-capable site (the optional round): the entry state, the draws marked live under
    // the activity bit, and every wire normalized to zero where inert (class (a): the hashes and
    // the arithmetic read them).
    let active = setup.path.active;
    let entry = active.map(|_| {
        tr.squeezed_halves()
            .expect("an inert-capable body starts after a squeeze")
    });
    // Every inactive FIELD draw is the zero dummy (the live sampler), so where the body is inert
    // its OOD scalar, shift scalar and their powers (the final weight's OOD and shift terms) are
    // zero. Position draws (`sample_u64_pow2`) ignore `live` and return speculative bits; their
    // consumers are neutral where inert: the path is gated by `active` with its siblings zeroed,
    // every fold factor is one and the shift power is zero (review R-ROUTE2-CHAIN L2).
    if mutation != SuccessorMutation::SamplerAlwaysLive {
        tr.set_live(active);
    }
    let zero_ext = b.ext_const(&FEE::zero());
    let zero_felt = b.felt_const(FE::zero());
    let live_ext = |b: &mut LfmBuilder, x: Ext| match active {
        Some(a) => b
            .select(Bit(a.addr()), zero_ext.as_cell(), x.as_cell())
            .0
            .as_ext(),
        None => x,
    };
    let live_cell = |b: &mut LfmBuilder, x: super::builder::Cell| match active {
        Some(a) => b.select(Bit(a.addr()), setup.path.zero_word, x).0,
        None => x,
    };
    let sumcheck: Vec<Vec<Ext>> = w
        .sumcheck
        .iter()
        .map(|ev| ev.iter().map(|&e| live_ext(b, e)).collect())
        .collect();
    let live_digest = |b: &mut LfmBuilder, d: &WrapDigest| {
        let cells: Vec<super::builder::Cell> = d.iter().map(|&c| live_cell(b, c)).collect();
        WrapDigest::from_cells(&cells)
    };
    let next_root = live_digest(b, &w.next_root);
    let next_cap_nodes: Vec<WrapDigest> = w.next_cap.iter().map(|n| live_digest(b, n)).collect();
    let y0 = live_ext(b, w.y0);
    let nonce = match active {
        Some(a) => Felt(
            b.select(Bit(a.addr()), zero_felt.as_cell(), w.nonce.as_cell())
                .0
                .addr(),
        ),
        None => w.nonce,
    };
    let blocks: Vec<Vec<Ext>> = w
        .blocks
        .iter()
        .map(|blk| blk.iter().map(|&e| live_ext(b, e)).collect())
        .collect();

    let one = b.ext_const(&FEE::one());
    let mut claim = claim_in;
    let mut alphas = Vec::with_capacity(setup.k);
    for evaluations in &sumcheck {
        for e in evaluations {
            tr.absorb_ext(b, *e);
        }
        let c = tr.sample_ext(b);
        claim = super::whir_poly::emit_sumcheck_round(b, claim, evaluations, c);
        alphas.push(c);
    }
    let lanes = super::whir_open::RootLanes::unpack(b, next_root);
    tr.absorb_digest_lanes(b, lanes.words());
    let z0 = tr.sample_ext(b);
    let mut powers = Vec::with_capacity(setup.max_succ + 1);
    powers.push(z0);
    for j in 0..setup.max_succ {
        let s = b.emul(powers[j], powers[j]);
        powers.push(s);
    }
    emit_ood_exclusion(b, &powers, &setup.exclusion, one);
    powers.truncate(setup.max_vars);
    tr.absorb_ext(b, y0);
    let ood_gamma = tr.sample_ext(b);
    claim = b.emul_add(ood_gamma, y0, claim);
    let gate = |m: SuccessorMutation| active.filter(|_| mutation != m);
    super::whir_transcript::emit_grind_check_live(
        b,
        tr,
        setup.grind as u8,
        nonce,
        gate(SuccessorMutation::UngatedGrind),
    );
    let next_cap = super::merkle_cap::CapCells::authenticate_at_live(
        b,
        &next_cap_nodes,
        setup.next_cap,
        lanes.words(),
        gate(SuccessorMutation::UngatedCap).map(|a| Bit(a.addr())),
    );
    let bits: Vec<Vec<super::builder::Bit>> = (0..setup.queries)
        .map(|_| tr.sample_u64_pow2(b, setup.width))
        .collect();
    let fold = super::whir_fold::RoundFold::prepare(b, &alphas);
    let strides =
        Domain::<crate::tables::types::GoldilocksField>::new(setup.k).expect("a two-adic domain");
    let mut folds = Vec::with_capacity(setup.queries);
    for (j, q) in bits.iter().enumerate() {
        let leaf =
            super::whir_open::emit_block_leaf(b, super::whir_open::BlockValues::Ext(&blocks[j]));
        emit_site_path(
            b,
            leaf,
            q,
            &w.siblings[j],
            &setup.path,
            current,
            SitePathMutation::Honest,
        );
        let x_inv = emit_point_at(b, q, &setup.fx);
        folds.push(fold.fold_at(b, &blocks[j], &strides, x_inv));
    }
    let gamma = tr.sample_ext(b);
    let mut power = gamma;
    let mut shift = Vec::with_capacity(setup.queries);
    for (j, (q, value)) in bits.iter().zip(&folds).enumerate() {
        if j > 0 && mutation != SuccessorMutation::ShiftNoPowers {
            power = b.emul(power, gamma);
        }
        let y = emit_point_at(b, q, &setup.fy);
        let mut point = Vec::with_capacity(setup.max_vars);
        point.push(y);
        for i in 1..setup.max_vars {
            let s = b.mul(point[i - 1], point[i - 1]);
            point.push(s);
        }
        claim = b.emul_add(power, *value, claim);
        shift.push((power, point));
    }
    tr.set_live(None);
    // Inert: the residual, the OOD and shift weights and the transcript are the entry's; the
    // next operation (the final body's first sumcheck append) absorbs, so the halves suffice.
    if let (Some(a), Some(entry)) = (active, entry) {
        let bit = Bit(a.addr());
        if mutation != SuccessorMutation::Unconditional {
            claim = b
                .select(bit, claim_in.as_cell(), claim.as_cell())
                .0
                .as_ext();
            let exit = tr
                .squeezed_halves()
                .expect("the body ends on the shift scalar's squeeze");
            let halves = entry
                .iter()
                .zip(&exit)
                .map(|(x, y)| Felt(b.select(bit, x.as_cell(), y.as_cell()).0.addr()))
                .collect();
            *tr = WhirTranscript::from_squeezed_halves(halves);
        }
    }
    SuccessorOut {
        claim,
        alphas,
        ood_gamma,
        ood_point: powers,
        next_cap,
        folds,
        shift,
    }
}

/// D-ROUTE2-OPENINGS piece 10 (round 0's round body): the wires after round 0's sumcheck
/// ([`emit_index_sumcheck`]): round 1's root and cap, its OOD answer, the query nonce, and per
/// query the leaf's `R0_MAX_POLYS · R0_BLOCK` base values (polynomial-major; blocks `p ≥ t` any
/// value: the leaf zeroes them) and [`R0_PATH_SLOTS`] sibling slots (the native path
/// right-aligned, [`emit_r0_path`]).
pub(crate) struct Round0Wires<'a> {
    pub next_root: super::edsl::WrapDigest,
    pub next_cap: &'a [super::edsl::WrapDigest],
    pub y0: Ext,
    pub nonce: Felt,
    pub values: &'a [Vec<Felt>],
    pub siblings: &'a [Vec<super::edsl::WrapDigest>],
}

/// The per-group part of [`emit_round0_body`]: the path setup, the fold point's and the shift
/// point's factors at round 0's data depth, the OOD exclusion's `(D_1, [h])` and the widths.
pub(crate) struct Round0BodySetup {
    path: R0PathSetup,
    fx: Vec<Felt>,
    fy: Vec<Felt>,
    exclusion: Vec<(usize, Felt)>,
    max_succ: usize,
    pub(crate) max_vars: usize,
    queries: usize,
    grind: usize,
    /// Round 1's cap height ([`site_cap`]: 6 at 128 bits, 7 at 160).
    next_cap: usize,
}

/// A test-only deviation of [`emit_round0_body`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Round0Mutation {
    Honest,
    /// The leaf's blocks summed without their `e_p` (every block weight one).
    NoEqCombine,
    /// The shift claim's point at the fold's factors (`g_D^(−q)`), not `ω_d^q`.
    ShiftAtFoldPoint,
}

/// [`Round0BodySetup`] from each admitted `(h, case)` (piece 1's oracle at the frame's config,
/// `t = 1`: round 0's depth, domains and query count do not depend on `t`) and `h`'s one-hot over
/// the class envelope. Per live `h`: round 0 folds [`R0_DATA_MESSAGES`] data variables at depth `d₀ = h − 5`
/// ([`emit_r0_path_setup`]'s rule) under a cap of [`R0_CAP`]; one query count for every `h`.
pub(crate) fn emit_round0_body_setup(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    cases: &[(usize, ChainCase)],
    grind: usize,
) -> Round0BodySetup {
    let at = |h: usize| cases.iter().find(|(x, _)| *x == h).map(|(_, c)| c);
    let mut queries = None;
    let (mut max_succ, mut max_vars) = (0, 0);
    for &(h, _) in h_onehot {
        let c = at(h).expect("a case at every admitted h");
        assert_eq!(
            c.schedule[0], R0_DATA_MESSAGES,
            "round 0 folds six data variables"
        );
        assert_eq!(c.depth(0) + 5, h, "round 0's depth is h - 5");
        assert!(c.depth(0) <= R0_MAX_DEPTH, "round 0 within its widest path");
        assert_eq!(c.caps[0], R0_CAP, "round 0's cap");
        assert!(
            *queries.get_or_insert(c.queries[0]) == c.queries[0],
            "one round-0 query count"
        );
        max_succ = max_succ.max(c.domain_log[1]);
        max_vars = max_vars.max(c.schedule[1..].iter().sum());
    }
    let path = emit_r0_path_setup(b, h_onehot, PathMutation::Honest);
    let fx = emit_site_factors(
        b,
        h_onehot,
        |h| at(h).map(|c| (c.depth(0), c.domain_log[0])),
        R0_MAX_DEPTH,
        true,
        FactorMutation::Honest,
    );
    let fy = emit_site_factors(
        b,
        h_onehot,
        |h| at(h).map(|c| (c.depth(0), c.depth(0))),
        R0_MAX_DEPTH,
        false,
        FactorMutation::Honest,
    );
    let exclusion = h_onehot
        .iter()
        .map(|&(h, sel)| (at(h).expect("a case").domain_log[1], sel))
        .collect();
    Round0BodySetup {
        path,
        fx,
        fy,
        exclusion,
        max_succ,
        max_vars,
        queries: queries.expect("an admitted h"),
        grind,
        next_cap: site_cap(cases, |_| Some(1)),
    }
}

/// ★ D-ROUTE2-OPENINGS piece 10 (round 0's round body) at a data `(h, t)`: natively
/// `whir_chain::emit_chain`'s round 0 after its sumcheck under the round form. Round 1's root
/// absorbed, `z₀` drawn and its exclusion selected by `h` ([`emit_ood_exclusion`], `D_1`), its
/// squarings to the widest OOD point; `y₀` absorbed, `γ_ood` drawn, `claim += γ_ood·y₀`; the query
/// grind; round 1's cap authenticated against its root (its height [`site_cap`]); `Q₀` positions, each ONE
/// draw at [`R0_MAX_DEPTH`] bits (its low `d₀` bits the native `q`); per query the joint leaf at `t`
/// ([`emit_round0_leaf`]: dead blocks zeroed), its path at `d₀` ([`emit_r0_path`], tree bits
/// reversed) into round 0's cap `current` (authenticated against the group's carried root by the
/// caller), the block `Σ_p e_p·block_p` (`e_p` zero past `t`: [`emit_index_sumcheck`]) folded with the
/// six data challenges at `g_{D₀}^(−q)`; then the shift `γ` and each query's claim at `ω_{d₀}^q` and
/// its squarings. Returns the round's [`SuccessorOut`] (`alphas` = the data challenges).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_round0_body(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    claim_in: Ext,
    data: &[Ext],
    eqs: &[Ext; R0_MAX_POLYS],
    w: &Round0Wires<'_>,
    leaf: &Round0Setup,
    setup: &Round0BodySetup,
    current: &super::merkle_cap::CapCells,
    mutation: Round0Mutation,
) -> SuccessorOut {
    use multilinear::whir::Domain;
    assert_eq!(data.len(), R0_DATA_MESSAGES, "round 0's data challenges");
    assert_eq!(w.values.len(), setup.queries, "one leaf a query");
    assert_eq!(w.siblings.len(), setup.queries, "one path a query");
    let one = b.ext_const(&FEE::one());
    let mut claim = claim_in;
    let lanes = super::whir_open::RootLanes::unpack(b, w.next_root);
    tr.absorb_digest_lanes(b, lanes.words());
    let z0 = tr.sample_ext(b);
    let mut powers = Vec::with_capacity(setup.max_succ + 1);
    powers.push(z0);
    for j in 0..setup.max_succ {
        let s = b.emul(powers[j], powers[j]);
        powers.push(s);
    }
    emit_ood_exclusion(b, &powers, &setup.exclusion, one);
    powers.truncate(setup.max_vars);
    tr.absorb_ext(b, w.y0);
    let ood_gamma = tr.sample_ext(b);
    claim = b.emul_add(ood_gamma, w.y0, claim);
    super::whir_transcript::emit_grind_check_live(b, tr, setup.grind as u8, w.nonce, None);
    let next_cap = super::merkle_cap::CapCells::authenticate_at_live(
        b,
        w.next_cap,
        setup.next_cap,
        lanes.words(),
        None,
    );
    let bits: Vec<Vec<super::builder::Bit>> = (0..setup.queries)
        .map(|_| tr.sample_u64_pow2(b, R0_MAX_DEPTH))
        .collect();
    let fold = super::whir_fold::RoundFold::prepare(b, data);
    let strides = Domain::<crate::tables::types::GoldilocksField>::new(R0_DATA_MESSAGES)
        .expect("a two-adic domain");
    let mut folds = Vec::with_capacity(setup.queries);
    for (j, q) in bits.iter().enumerate() {
        let (digest, effective) = emit_round0_leaf(b, leaf, &w.values[j], LeafMutation::Honest);
        emit_r0_path(
            b,
            digest,
            q,
            &w.siblings[j],
            &setup.path,
            current,
            PathMutation::Honest,
        );
        let block: Vec<Ext> = (0..R0_BLOCK)
            .map(|i| {
                let mut acc = b.ext_const(&FEE::zero());
                for (p, &e) in eqs.iter().enumerate() {
                    let v = effective[p * R0_BLOCK + i];
                    let term = if mutation == Round0Mutation::NoEqCombine {
                        b.emul_base(one, v)
                    } else {
                        b.emul_base(e, v)
                    };
                    acc = b.eadd(acc, term);
                }
                acc
            })
            .collect();
        let x_inv = emit_point_at(b, q, &setup.fx);
        folds.push(fold.fold_at(b, &block, &strides, x_inv));
    }
    let gamma = tr.sample_ext(b);
    let mut power = gamma;
    let mut shift = Vec::with_capacity(setup.queries);
    let fy = if mutation == Round0Mutation::ShiftAtFoldPoint {
        &setup.fx
    } else {
        &setup.fy
    };
    for (j, (q, value)) in bits.iter().zip(&folds).enumerate() {
        if j > 0 {
            power = b.emul(power, gamma);
        }
        let y = emit_point_at(b, q, fy);
        let mut point = Vec::with_capacity(setup.max_vars);
        point.push(y);
        for i in 1..setup.max_vars {
            let s = b.mul(point[i - 1], point[i - 1]);
            point.push(s);
        }
        claim = b.emul_add(power, *value, claim);
        shift.push((power, point));
    }
    SuccessorOut {
        claim,
        alphas: data.to_vec(),
        ood_gamma,
        ood_point: powers,
        next_cap,
        folds,
        shift,
    }
}

/// D-ROUTE2-OPENINGS piece 10 (the composed chain): one group's carried WHIR chain at the
/// envelope's widest shape. Round 0's cap ([`R0_CAP`]) and its [`R0_DATA_MESSAGES`] +
/// [`R0_INDEX_MESSAGES`] message slots, round 0's body, round 1, the optional round (normalized
/// where inert), the final round's messages and body, and [`TAIL_SLOTS`] tail message slots.
pub(crate) struct ChainWires<'a> {
    pub r0_cap: &'a [super::edsl::WrapDigest],
    pub r0_messages: &'a [Vec<Ext>],
    pub r0: Round0Wires<'a>,
    pub first: SuccessorWires<'a>,
    pub optional: SuccessorWires<'a>,
    pub final_messages: &'a [Vec<Ext>],
    pub fin: FinalWires<'a>,
    pub tail: &'a [Vec<Ext>],
}

/// The per-group part of [`emit_chain_bounded`]: every body's setup from `(h, t)`'s one-hots.
pub(crate) struct ChainSetup {
    pub(crate) leaf: Round0Setup,
    r0: Round0BodySetup,
    first: SuccessorSetup,
    optional: SuccessorSetup,
    fin: FinalSetup,
}

impl ChainSetup {
    /// Round 1's successor activity (`None`: live at every admitted `h`).
    fn first_active(&self) -> Option<Felt> {
        self.first.path.active
    }

    /// The optional round's activity (`None`: live at every admitted `h`).
    pub(crate) fn optional_active(&self) -> Option<Felt> {
        self.optional.path.active
    }

    /// The final round's sumcheck messages.
    pub(crate) fn final_messages(&self) -> usize {
        self.fin.k
    }
}

/// [`ChainSetup`] from `h`'s and `t`'s one-hots and each admitted `(h, case)` (piece 1's oracle at
/// the frame's config, `t = 1`).
pub(crate) fn emit_chain_setup(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    t_onehot: &[(usize, Felt)],
    cases: &[(usize, ChainCase)],
    grind: usize,
) -> ChainSetup {
    ChainSetup {
        leaf: emit_round0_setup(b, t_onehot, LeafMutation::Honest),
        r0: emit_round0_body_setup(b, h_onehot, cases, grind),
        first: emit_successor_setup(
            b,
            h_onehot,
            cases,
            Site::First,
            grind,
            SuccessorMutation::Honest,
        ),
        optional: emit_successor_setup(
            b,
            h_onehot,
            cases,
            Site::Optional,
            grind,
            SuccessorMutation::Honest,
        ),
        fin: emit_final_setup(b, h_onehot, cases, grind),
    }
}

/// What [`emit_chain_bounded`] hands its closing: the residual after the tail, round 0's data
/// and index challenges and `e_p`, each body's out, the final round's challenges and values, the
/// tail, `f(α)` (the tiled final values' MLE at the tail's point) and the chain's own weight
/// terms (every OOD and shift claim's `γ·eq` over the data suffix after it).
pub(crate) struct ChainOut {
    pub claim: Ext,
    pub data0: Vec<Ext>,
    pub rho: [Ext; R0_INDEX_MESSAGES],
    pub eqs: [Ext; R0_MAX_POLYS],
    pub r0: SuccessorOut,
    pub first: SuccessorOut,
    pub optional: SuccessorOut,
    pub final_alphas: Vec<Ext>,
    pub fin: FinalOut,
    pub tail: Tail,
    pub final_value: Ext,
    pub chain_weight: Ext,
}

/// ★ D-ROUTE2-OPENINGS piece 10 (the composed chain at a data `(h, t)`): natively
/// `whir_chain::emit_chain` over the group's run, from the transcript after `γ′`. Round 0's cap
/// against the group's carried root; round 0's sumcheck at a counted index
/// ([`emit_index_sumcheck`], from `claimed`); round 0's body ([`emit_round0_body`]); round 1 and
/// the optional round ([`emit_successor_body`], the optional one inert where `h` has no such round:
/// its residual and transcript are its entry's, its draws the live sampler's zeros); the final
/// site opens the LAST LIVE successor's tree ([`super::merkle_cap::CapCells::select_live`] by the
/// optional round's activity); the final round's sumcheck messages and body ([`emit_final_body`]);
/// the tail ([`emit_tail`]); `f(α)` = the tiled values' MLE at the tail's point (the native final
/// value, never a prover word); every OOD and shift claim's weight `γ·eq(P, α_suffix)` at its data
/// suffix ([`emit_suffix_eq`]: round 0's after round 0, round 1's after round 1, the optional
/// round's after it). The caller adds the layout's weight at the data point and checks
/// `claim = weight·f(α)` ([`emit_chain_final_check`]).
pub(crate) fn emit_chain_bounded(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    claimed: Ext,
    root_lanes: &[[Felt; 4]],
    w: &ChainWires<'_>,
    s: &ChainSetup,
) -> ChainOut {
    use super::builder::Bit;
    // D-160-FV-LEVERS piece 2: round 0's openings read their cap node by index (a table a word
    // position) where the node is three words; elsewhere the cap's own mode.
    let cap0 =
        super::merkle_cap::CapCells::authenticate_at_live(b, w.r0_cap, R0_CAP, root_lanes, None)
            .with_word_tables(b);
    #[cfg(feature = "r2-fault")]
    let (index_mutation, tail_mutation) = r2_fault_dead_a();
    #[cfg(not(feature = "r2-fault"))]
    let (index_mutation, tail_mutation) = (IndexMutation::Honest, TailMutation::Honest);
    let idx = emit_index_sumcheck(b, tr, claimed, w.r0_messages, &s.leaf, index_mutation);
    let r0 = emit_round0_body(
        b,
        tr,
        idx.claim,
        &idx.data,
        &idx.eqs,
        &w.r0,
        &s.leaf,
        &s.r0,
        &cap0,
        Round0Mutation::Honest,
    );
    let first = emit_successor_body(
        b,
        tr,
        r0.claim,
        &w.first,
        &s.first,
        &r0.next_cap,
        SuccessorMutation::Honest,
    );
    let optional = emit_successor_body(
        b,
        tr,
        first.claim,
        &w.optional,
        &s.optional,
        &first.next_cap,
        SuccessorMutation::Honest,
    );
    let active = s.optional.path.active;
    let current = match active {
        None => None,
        Some(a) => Some(super::merkle_cap::CapCells::select_live(
            b,
            Bit(a.addr()),
            &optional.next_cap,
            &first.next_cap,
        )),
    };
    let current = current.as_ref().unwrap_or(&optional.next_cap);
    assert_eq!(
        w.final_messages.len(),
        s.fin.k,
        "the final round's messages"
    );
    let mut claim = optional.claim;
    let mut final_alphas = Vec::with_capacity(s.fin.k);
    for values in w.final_messages {
        for &v in values {
            tr.absorb_ext(b, v);
        }
        let c = tr.sample_ext(b);
        claim = super::whir_poly::emit_sumcheck_round(b, claim, values, c);
        final_alphas.push(c);
    }
    let fin = emit_final_body(
        b,
        tr,
        &w.fin,
        &s.fin,
        current,
        s.fin.early_path.as_ref().map(|_| &r0.next_cap),
        &final_alphas,
        FinalMutation::Honest,
    );
    let tail = emit_tail(b, tr, claim, w.tail, &s.fin.v_onehot, tail_mutation);
    let final_value = super::whir_chain::emit_mle_eval(b, &fin.tiled, &tail.point);
    // The data suffix after round 0 at its fixed slots: round 1, the optional round, the final
    // round and the tail.
    let alphas: Vec<Ext> = first
        .alphas
        .iter()
        .chain(&optional.alphas)
        .chain(&final_alphas)
        .chain(&tail.point)
        .copied()
        .collect();
    let slots = emit_suffix_slots(b, &alphas, s.first_active(), active, &s.fin.v_onehot);
    let one = b.ext_const(&FEE::one());
    let mut chain_weight = b.ext_const(&FEE::zero());
    for (out, start) in [
        (&r0, SuffixStart::AfterRound0),
        (&first, SuffixStart::AfterFirst),
        (&optional, SuffixStart::AfterOptional),
    ] {
        let eq = emit_suffix_eq(b, &out.ood_point, start, &slots, SuffixMutation::Honest);
        chain_weight = b.emul_add(out.ood_gamma, eq, chain_weight);
        for (power, point) in &out.shift {
            let point: Vec<Ext> = point.iter().map(|&y| b.emul_base(one, y)).collect();
            let eq = emit_suffix_eq(b, &point, start, &slots, SuffixMutation::Honest);
            chain_weight = b.emul_add(*power, eq, chain_weight);
        }
    }
    ChainOut {
        claim: tail.claim,
        data0: idx.data,
        rho: idx.rho,
        eqs: idx.eqs,
        r0,
        first,
        optional,
        final_alphas,
        fin,
        tail,
        final_value,
        chain_weight,
    }
}

/// The chain's closing (natively the end of `emit_chain`): `weight = layout_weight + the chain's
/// OOD and shift weights`, then `claim = weight·f(α)` ([`super::whir_chain::emit_final_check`]).
pub(crate) fn emit_chain_final_check(b: &mut LfmBuilder, out: &ChainOut, layout_weight: Ext) {
    let one = b.ext_const(&FEE::one());
    let weight = b.eadd(layout_weight, out.chain_weight);
    super::whir_chain::emit_final_check(b, out.claim, weight, out.final_value, one);
}

/// One successor site's bounded wires, owned ([`SuccessorWires`]).
#[derive(Clone)]
pub(crate) struct SuccessorOwned {
    sumcheck: Vec<Vec<Ext>>,
    next_root: super::edsl::WrapDigest,
    next_cap: Vec<super::edsl::WrapDigest>,
    y0: Ext,
    nonce: Felt,
    blocks: Vec<Vec<Ext>>,
    siblings: Vec<Vec<super::edsl::WrapDigest>>,
}

impl SuccessorOwned {
    fn wires(&self) -> SuccessorWires<'_> {
        SuccessorWires {
            sumcheck: &self.sumcheck,
            next_root: self.next_root,
            next_cap: &self.next_cap,
            y0: self.y0,
            nonce: self.nonce,
            blocks: &self.blocks,
            siblings: &self.siblings,
        }
    }
}

/// The kind of a hinted dead cell ([`DeadCells::Hinted`]), so a test fills its arena word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeadKind {
    Felt,
    Ext,
    /// A digest word: four `u32` lanes.
    Word,
}

/// Packer / arena layout (review R-ROUTE2-H1-CLOSING M2; R-ROUTE2-CHAIN question 3): which
/// envelope slot a dead cell fills. Class (a) (`IndexMessage`, `TailMessage`): a constraint
/// reads the value and asserts it zero, so the packer writes zero and a nonzero cell is refused.
/// Class (b) (every other): normalized by a select before any hash, fold or absorb reads it, so
/// its raw value is read only by the select's unused input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DeadSlot {
    /// (a) Round 0's index message slots `j >= ceil(log2 t)` (`emit_index_sumcheck`).
    IndexMessage,
    /// (a) The tail's message slots `j >= v` (`emit_tail`).
    TailMessage,
    /// (b) Round 0's value blocks `p >= t` (packed-word select to zero).
    R0Value,
    /// (b) Round 0's identity sibling slots (left of a right-aligned path; parent not taken).
    R0Sibling,
    /// (b) Successor and final path slots past the live depth (walked digest taken at `p`).
    SitePath,
    /// (b) The whole inert first successor.
    First,
    /// (b) The whole inert optional successor (`live_ext` / `live_cell`, path selectors).
    Optional,
    /// (b) Final values past `L`.
    FinalValue,
    /// (b) Final queries past the live `Q` (blocks and siblings).
    FinalQuery,
}

impl DeadSlot {
    /// Class (a): asserted zero by a constraint.
    pub(crate) fn asserted(self) -> bool {
        matches!(self, Self::IndexMessage | Self::TailMessage)
    }

    /// Class (b)'s categories (the junk tests' one-at-a-time list).
    pub(crate) const FREE: [Self; 7] = [
        Self::R0Value,
        Self::R0Sibling,
        Self::SitePath,
        Self::First,
        Self::Optional,
        Self::FinalValue,
        Self::FinalQuery,
    ];
}

/// Where [`ChainWiresOwned::from_native_with`]'s dead slots come from: canonical zero constants
/// (the per-block leaf), or fresh arena hints (review R-ROUTE2-CHAIN M1's junk test, and the
/// tuple program's witness cells): `kinds` records each hinted cell's kind in arena order. The
/// two ASSERTED-zero slot kinds (dead round-0 index messages, dead tail messages) stay zero
/// constants unless `asserted` is set (then hinted too: junk there must be refused).
pub(crate) enum DeadCells {
    /// Zero constants; the zero digest word packed once (as the leaf always had it).
    Zero(Option<super::builder::Cell>),
    Hinted {
        arena: super::instr::ArenaId,
        at: u32,
        kinds: Vec<DeadKind>,
        /// Each hinted cell's slot, in arena order (with `kinds`).
        slots: Vec<DeadSlot>,
        asserted: bool,
    },
}

impl DeadCells {
    fn hint(
        &mut self,
        b: &mut LfmBuilder,
        kind: DeadKind,
        slot: DeadSlot,
    ) -> Option<super::builder::Cell> {
        let Self::Hinted {
            arena,
            at,
            kinds,
            slots,
            ..
        } = self
        else {
            return None;
        };
        let cell = match kind {
            DeadKind::Felt => b.hint_felt(*arena, *at).as_cell(),
            DeadKind::Ext | DeadKind::Word => b.hint_word(*arena, *at),
        };
        *at += 1;
        kinds.push(kind);
        slots.push(slot);
        Some(cell)
    }

    pub(crate) fn felt(&mut self, b: &mut LfmBuilder, slot: DeadSlot) -> Felt {
        match self.hint(b, DeadKind::Felt, slot) {
            Some(c) => Felt(c.addr()),
            None => b.felt_const(FE::zero()),
        }
    }

    pub(crate) fn ext(&mut self, b: &mut LfmBuilder, slot: DeadSlot) -> Ext {
        match self.hint(b, DeadKind::Ext, slot) {
            Some(c) => c.as_ext(),
            None => b.ext_const(&FEE::zero()),
        }
    }

    pub(crate) fn ext_asserted(&mut self, b: &mut LfmBuilder, slot: DeadSlot) -> Ext {
        debug_assert!(slot.asserted(), "an asserted slot");
        match self {
            Self::Hinted { asserted: true, .. } => self.ext(b, slot),
            _ => b.ext_const(&FEE::zero()),
        }
    }

    pub(crate) fn digest(&mut self, b: &mut LfmBuilder, slot: DeadSlot) -> super::edsl::WrapDigest {
        let mut word = |b: &mut LfmBuilder| match self {
            Self::Zero(cached) => *cached.get_or_insert_with(|| {
                let zf = b.felt_const(FE::zero());
                b.pack_word([zf; 4])
            }),
            Self::Hinted { .. } => self.hint(b, DeadKind::Word, slot).expect("a hinted word"),
        };
        // One word a node word (two; three under `blake2b-320`), in order.
        let cells: Vec<super::builder::Cell> =
            (0..super::edsl::NODE_WORDS).map(|_| word(b)).collect();
        super::edsl::WrapDigest::from_cells(&cells)
    }
}

/// [`ChainWires`], owned: B7a's per-block adapter fills it from the native chain's own wires
/// ([`ChainWiresOwned::from_native`]); the tuple program's arena layout (piece 2c) fills it from
/// bounded arena words.
#[derive(Clone)]
pub(crate) struct ChainWiresOwned {
    r0_cap: Vec<super::edsl::WrapDigest>,
    r0_messages: Vec<Vec<Ext>>,
    r0_next_root: super::edsl::WrapDigest,
    r0_next_cap: Vec<super::edsl::WrapDigest>,
    r0_y0: Ext,
    r0_nonce: Felt,
    r0_values: Vec<Vec<Felt>>,
    r0_siblings: Vec<Vec<super::edsl::WrapDigest>>,
    first: SuccessorOwned,
    optional: SuccessorOwned,
    final_messages: Vec<Vec<Ext>>,
    fin_values: Vec<Ext>,
    fin_nonce: Felt,
    fin_blocks: Vec<Vec<Ext>>,
    fin_siblings: Vec<Vec<super::edsl::WrapDigest>>,
    tail: Vec<Vec<Ext>>,
}

/// A site's widest sibling count and its query count over the admitted cases (`None`: inert
/// at every case).
fn site_dims(
    cases: &[(usize, ChainCase)],
    round_of: impl Fn(&ChainCase) -> Option<usize>,
) -> Option<(usize, usize)> {
    let live: Vec<(usize, usize)> = cases
        .iter()
        .filter_map(|(_, c)| round_of(c).map(|r| (c.depth(r) - c.caps[r], c.queries[r])))
        .collect();
    let p = live.iter().map(|x| x.0).max()?;
    let q = live.iter().map(|x| x.1).max()?;
    Some((p, q))
}

impl ChainWiresOwned {
    /// The bounded wires borrowed.
    pub(crate) fn wires(&self) -> ChainWires<'_> {
        ChainWires {
            r0_cap: &self.r0_cap,
            r0_messages: &self.r0_messages,
            r0: Round0Wires {
                next_root: self.r0_next_root,
                next_cap: &self.r0_next_cap,
                y0: self.r0_y0,
                nonce: self.r0_nonce,
                values: &self.r0_values,
                siblings: &self.r0_siblings,
            },
            first: self.first.wires(),
            optional: self.optional.wires(),
            final_messages: &self.final_messages,
            fin: FinalWires {
                values: &self.fin_values,
                nonce: self.fin_nonce,
                blocks: &self.fin_blocks,
                siblings: &self.fin_siblings,
            },
            tail: &self.tail,
        }
    }

    /// B7a (per block): the bounded wires of a native run's chain (`rounds` at `shape`, the run's
    /// true `(h, t)`), its cells placed at the envelope's widest slots (`cases`): round 0's index
    /// messages at their slots, its leaf values padded to four blocks, its path right-aligned;
    /// successor and final paths left-aligned; the final values padded to 512; the optional round
    /// all zero where this `h` has none; the tail's messages padded to nine. Every dead cell is a
    /// zero constant (canonical).
    pub(crate) fn from_native(
        b: &mut LfmBuilder,
        rounds: &[super::whir_chain::ChainRoundWires<'_>],
        shape: &super::whir_chain::ChainShape,
        cases: &[(usize, ChainCase)],
    ) -> Result<Self, String> {
        Self::from_native_with(b, rounds, shape, cases, &mut DeadCells::Zero(None))
    }

    /// [`Self::from_native`] with the dead slots from `dead` (zero constants, or hinted cells).
    pub(crate) fn from_native_with(
        b: &mut LfmBuilder,
        rounds: &[super::whir_chain::ChainRoundWires<'_>],
        shape: &super::whir_chain::ChainShape,
        cases: &[(usize, ChainCase)],
        dead: &mut DeadCells,
    ) -> Result<Self, String> {
        use super::edsl::WrapDigest;
        use super::whir_open::{BlockValues, Siblings};
        let rf = (0..shape.rounds())
            .find(|&r| shape.final_vars_at(r).is_some())
            .ok_or("route 2 chain: no final-polynomial round")?;
        if !(1..=3).contains(&rf) || shape.schedule[0] != R0_DATA_MESSAGES {
            return Err(format!(
                "route 2 chain: final round {rf}, round 0 folds {}: outside the envelope",
                shape.schedule[0]
            ));
        }
        let m = shape.index_vars();
        let r0 = &rounds[0];
        let mut r0_messages: Vec<Vec<Ext>> = r0.sumcheck.to_vec();
        if r0_messages.len() != R0_DATA_MESSAGES + m {
            return Err("route 2 chain: round 0's messages".into());
        }
        while r0_messages.len() < R0_DATA_MESSAGES + R0_INDEX_MESSAGES {
            // Asserted zero where dead (`emit_index_sumcheck`): the packer emits zeros.
            let pair = vec![
                dead.ext_asserted(b, DeadSlot::IndexMessage),
                dead.ext_asserted(b, DeadSlot::IndexMessage),
            ];
            r0_messages.push(pair);
        }
        let d0 = shape.current_depth(0);
        let path_of = |q: &super::whir_chain::QueryOpening<'_>| -> Vec<WrapDigest> {
            let Siblings::Child(s) = q.siblings;
            s.to_vec()
        };
        let mut r0_values = Vec::with_capacity(r0.current.len());
        let mut r0_siblings = Vec::with_capacity(r0.current.len());
        for q in r0.current {
            let BlockValues::Base(v) = q.values else {
                return Err("route 2 chain: round 0's block is base-field".into());
            };
            let mut v = v.to_vec();
            while v.len() < R0_MAX_POLYS * R0_BLOCK {
                v.push(dead.felt(b, DeadSlot::R0Value));
            }
            r0_values.push(v);
            let path = path_of(q);
            if path.len() != d0 - R0_CAP {
                return Err("route 2 chain: round 0's path".into());
            }
            let mut slots: Vec<WrapDigest> = (path.len()..R0_PATH_SLOTS)
                .map(|_| dead.digest(b, DeadSlot::R0Sibling))
                .collect();
            slots.extend(path);
            r0_siblings.push(slots);
        }
        let succ = |b: &mut LfmBuilder,
                    dead: &mut DeadCells,
                    r: usize,
                    dims: Option<(usize, usize)>|
         -> Result<SuccessorOwned, String> {
            let (pmax, qmax) = dims.ok_or("route 2 chain: a site with no live case")?;
            let w = &rounds[r];
            let blocks: Vec<Vec<Ext>> = w
                .current
                .iter()
                .map(|q| match q.values {
                    BlockValues::Ext(v) => Ok(v.to_vec()),
                    BlockValues::Base(_) => {
                        Err("route 2 chain: a successor block is extension-valued")
                    }
                })
                .collect::<Result<_, _>>()?;
            if blocks.len() != qmax {
                return Err(format!(
                    "route 2 chain: round {r} opens {} of {qmax}",
                    blocks.len()
                ));
            }
            let siblings = w
                .current
                .iter()
                .map(|q| {
                    let mut p = path_of(q);
                    while p.len() < pmax {
                        p.push(dead.digest(b, DeadSlot::SitePath));
                    }
                    p
                })
                .collect();
            Ok(SuccessorOwned {
                sumcheck: w.sumcheck.to_vec(),
                next_root: w.next_root.ok_or("route 2 chain: a successor root")?,
                next_cap: rounds[r + 1].current_cap.to_vec(),
                y0: w
                    .ood_value
                    .ok_or("route 2 chain: a successor's OOD value")?,
                nonce: w.nonces.query.ok_or("route 2 chain: a query nonce")?,
                blocks,
                siblings,
            })
        };
        let mut successor = |site, r, slot| -> Result<SuccessorOwned, String> {
            let dims = site_dims(cases, |c| c.site_round(site));
            if rf > r {
                return succ(b, dead, r, dims);
            }
            let (pmax, qmax) = dims.ok_or("route 2 chain: no successor site")?;
            let k = cases
                .iter()
                .find_map(|(_, c)| c.site_round(site).map(|r| c.schedule[r]))
                .ok_or("route 2 chain: the successor site's k")?;
            Ok(SuccessorOwned {
                sumcheck: (0..k)
                    .map(|_| vec![dead.ext(b, slot), dead.ext(b, slot)])
                    .collect(),
                next_root: dead.digest(b, slot),
                next_cap: (0..1usize << site_cap(cases, |c| c.site_round(site).map(|r| r + 1)))
                    .map(|_| dead.digest(b, slot))
                    .collect(),
                y0: dead.ext(b, slot),
                nonce: dead.felt(b, slot),
                blocks: (0..qmax)
                    .map(|_| (0..16).map(|_| dead.ext(b, slot)).collect())
                    .collect(),
                siblings: (0..qmax)
                    .map(|_| (0..pmax).map(|_| dead.digest(b, slot)).collect())
                    .collect(),
            })
        };
        let first = successor(Site::First, 1, DeadSlot::First)?;
        let optional = successor(Site::Optional, 2, DeadSlot::Optional)?;
        let fw = &rounds[rf];
        let (fp, fq) = site_dims(cases, |c| c.final_at.map(|(r, _)| r))
            .ok_or("route 2 chain: the final site")?;
        let mut fin_values = fw.final_poly.to_vec();
        while fin_values.len() < FINAL_MAX_VALUES {
            fin_values.push(dead.ext(b, DeadSlot::FinalValue));
        }
        let mut fin_blocks = Vec::with_capacity(fq);
        let mut fin_siblings = Vec::with_capacity(fq);
        for q in fw.current {
            let BlockValues::Ext(v) = q.values else {
                return Err("route 2 chain: a final block is extension-valued".into());
            };
            fin_blocks.push(v.to_vec());
            let mut p = path_of(q);
            while p.len() < fp {
                p.push(dead.digest(b, DeadSlot::SitePath));
            }
            fin_siblings.push(p);
        }
        while fin_blocks.len() < fq {
            fin_blocks.push((0..16).map(|_| dead.ext(b, DeadSlot::FinalQuery)).collect());
            fin_siblings.push(
                (0..fp)
                    .map(|_| dead.digest(b, DeadSlot::FinalQuery))
                    .collect(),
            );
        }
        let mut tail: Vec<Vec<Ext>> = rounds[rf + 1..]
            .iter()
            .flat_map(|w| w.sumcheck.iter().cloned())
            .collect();
        if tail.len() > TAIL_SLOTS {
            return Err("route 2 chain: the tail".into());
        }
        while tail.len() < TAIL_SLOTS {
            // Asserted zero where dead (`emit_tail`): the packer emits zeros.
            let pair = vec![
                dead.ext_asserted(b, DeadSlot::TailMessage),
                dead.ext_asserted(b, DeadSlot::TailMessage),
            ];
            tail.push(pair);
        }
        Ok(Self {
            r0_cap: r0.current_cap.to_vec(),
            r0_messages,
            r0_next_root: r0.next_root.ok_or("route 2 chain: round 1's root")?,
            r0_next_cap: rounds[1].current_cap.to_vec(),
            r0_y0: r0.ood_value.ok_or("route 2 chain: round 0's OOD value")?,
            r0_nonce: r0
                .nonces
                .query
                .ok_or("route 2 chain: round 0's query nonce")?,
            r0_values,
            r0_siblings,
            first,
            optional,
            final_messages: fw.sumcheck.to_vec(),
            fin_values,
            fin_nonce: fw
                .nonces
                .query
                .ok_or("route 2 chain: the final query nonce")?,
            fin_blocks,
            fin_siblings,
            tail,
        })
    }
}

/// Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): a successor site's cells in the ONE
/// canonical order ([`ChainWiresOwned::walk`]).
impl SuccessorOwned {
    fn walk(
        &self,
        f: &mut dyn FnMut(Cell) -> Cell,
        lens: &mut Vec<usize>,
        label: &mut dyn FnMut(&'static str),
    ) -> Self {
        label("sumcheck");
        let sumcheck = walk_ext2(&self.sumcheck, f, lens);
        label("next_root");
        let next_root = walk_digest(self.next_root, f, lens);
        label("next_cap");
        let next_cap = walk_digests(&self.next_cap, f, lens);
        label("y0");
        let y0 = f(self.y0.as_cell()).as_ext();
        label("nonce");
        let nonce = Felt(f(self.nonce.as_cell()).addr());
        label("blocks");
        let blocks = walk_ext2(&self.blocks, f, lens);
        label("siblings");
        let siblings = self
            .siblings
            .iter()
            .map(|p| walk_digests(p, f, lens))
            .collect();
        Self {
            sumcheck,
            next_root,
            next_cap,
            y0,
            nonce,
            blocks,
            siblings,
        }
    }
}

fn walk_digest(
    d: super::edsl::WrapDigest,
    f: &mut dyn FnMut(Cell) -> Cell,
    lens: &mut Vec<usize>,
) -> super::edsl::WrapDigest {
    lens.push(d.len());
    let cells: Vec<Cell> = d.cells().iter().map(|&c| f(c)).collect();
    super::edsl::WrapDigest::from_cells(&cells)
}

fn walk_digests(
    v: &[super::edsl::WrapDigest],
    f: &mut dyn FnMut(Cell) -> Cell,
    lens: &mut Vec<usize>,
) -> Vec<super::edsl::WrapDigest> {
    lens.push(v.len());
    v.iter().map(|&d| walk_digest(d, f, lens)).collect()
}

fn walk_ext2(
    v: &[Vec<Ext>],
    f: &mut dyn FnMut(Cell) -> Cell,
    lens: &mut Vec<usize>,
) -> Vec<Vec<Ext>> {
    lens.push(v.len());
    v.iter()
        .map(|x| {
            lens.push(x.len());
            x.iter().map(|&e| f(e.as_cell()).as_ext()).collect()
        })
        .collect()
}

impl ChainWiresOwned {
    /// ★ Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): the ONE canonical order of the
    /// envelope's cells, both sides: `f` maps each cell in order (the leaf's
    /// [`hint_envelope`] hints the next arena word; [`envelope_layout`] reads back where
    /// [`Self::from_native_with`] put each native word) and `lens` records every vector's length
    /// and every digest's width in the same order (the envelope's dims: equal at every admitted
    /// `(h, t)` of a class).
    pub(crate) fn walk(&self, f: &mut dyn FnMut(Cell) -> Cell, lens: &mut Vec<usize>) -> Self {
        self.walk_labeled(f, lens, &mut |_, _| {})
    }

    /// [`Self::walk`], with `label(site, field)` called before each field (the tests' per-field
    /// live-word arms).
    pub(crate) fn walk_labeled(
        &self,
        f: &mut dyn FnMut(Cell) -> Cell,
        lens: &mut Vec<usize>,
        label: &mut dyn FnMut(&'static str, &'static str),
    ) -> Self {
        label("r0", "cap");
        let r0_cap = walk_digests(&self.r0_cap, f, lens);
        label("r0", "messages");
        let r0_messages = walk_ext2(&self.r0_messages, f, lens);
        label("r0", "next_root");
        let r0_next_root = walk_digest(self.r0_next_root, f, lens);
        label("r0", "next_cap");
        let r0_next_cap = walk_digests(&self.r0_next_cap, f, lens);
        label("r0", "y0");
        let r0_y0 = f(self.r0_y0.as_cell()).as_ext();
        label("r0", "nonce");
        let r0_nonce = Felt(f(self.r0_nonce.as_cell()).addr());
        label("r0", "values");
        lens.push(self.r0_values.len());
        let r0_values = self
            .r0_values
            .iter()
            .map(|v| {
                lens.push(v.len());
                v.iter().map(|&x| Felt(f(x.as_cell()).addr())).collect()
            })
            .collect();
        label("r0", "siblings");
        lens.push(self.r0_siblings.len());
        let r0_siblings = self
            .r0_siblings
            .iter()
            .map(|p| walk_digests(p, f, lens))
            .collect();
        let first = self.first.walk(f, lens, &mut |x| label("first", x));
        let optional = self.optional.walk(f, lens, &mut |x| label("optional", x));
        label("final", "messages");
        let final_messages = walk_ext2(&self.final_messages, f, lens);
        label("final", "values");
        lens.push(self.fin_values.len());
        let fin_values = self
            .fin_values
            .iter()
            .map(|&e| f(e.as_cell()).as_ext())
            .collect();
        label("final", "nonce");
        let fin_nonce = Felt(f(self.fin_nonce.as_cell()).addr());
        label("final", "blocks");
        let fin_blocks = walk_ext2(&self.fin_blocks, f, lens);
        label("final", "siblings");
        lens.push(self.fin_siblings.len());
        let fin_siblings = self
            .fin_siblings
            .iter()
            .map(|p| walk_digests(p, f, lens))
            .collect();
        label("tail", "messages");
        let tail = walk_ext2(&self.tail, f, lens);
        Self {
            r0_cap,
            r0_messages,
            r0_next_root,
            r0_next_cap,
            r0_y0,
            r0_nonce,
            r0_values,
            r0_siblings,
            first,
            optional,
            final_messages,
            fin_values,
            fin_nonce,
            fin_blocks,
            fin_siblings,
            tail,
        }
    }

    /// Each canonical cell's (site, field) label.
    pub(crate) fn cell_labels(&self) -> Vec<(&'static str, &'static str)> {
        let cur = std::cell::Cell::new(("", ""));
        let mut out = Vec::new();
        self.walk_labeled(
            &mut |c| {
                out.push(cur.get());
                c
            },
            &mut Vec::new(),
            &mut |site, field| cur.set((site, field)),
        );
        out
    }

    /// Every cell in the canonical order.
    pub(crate) fn cells(&self) -> Vec<Cell> {
        let mut out = Vec::new();
        self.walk(
            &mut |c| {
                out.push(c);
                c
            },
            &mut Vec::new(),
        );
        out
    }

    /// The envelope's dims (every length in the canonical order).
    pub(crate) fn dims(&self) -> Vec<usize> {
        let mut lens = Vec::new();
        self.walk(&mut |c| c, &mut lens);
        lens
    }
}

/// Where one envelope word comes from ([`EnvelopeLayout`]): native word `i` of the run's rounds
/// (as [`super::whir_chain::try_push_round_words`] writes them), or a dead slot (the packer writes
/// zero, the canonical value; class (a) slots must be zero, class (b) are free).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnvelopeSlot {
    Native(u32),
    Dead(DeadSlot, DeadKind),
}

/// ★ Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): a variable group's chain at its
/// class's envelope. `template` holds the envelope's SHAPE (its cells are a scratch builder's,
/// never emitted): the leaf hints a struct of that shape at fixed arena offsets
/// ([`hint_envelope`]); `slots[k]` is envelope word `k`'s source at one native `(h, t)`, read off
/// [`ChainWiresOwned::from_native_with`] itself (the reviewed placement; no second copy).
pub(crate) struct EnvelopeLayout {
    pub(crate) template: ChainWiresOwned,
    pub(crate) slots: Vec<EnvelopeSlot>,
}

impl EnvelopeLayout {
    /// The envelope's words (one per cell): the arena a variable group's chain takes in X.
    pub(crate) fn words(&self) -> usize {
        self.slots.len()
    }
}

/// A run's shape at `t` polynomials (the run itself for one).
pub(crate) fn run_shape_at(
    shape: &super::whir_chain::ChainShape,
    t: usize,
) -> super::whir_chain::ChainShape {
    if t > 1 { shape.run(t) } else { shape.clone() }
}

type LayoutCache = std::sync::Mutex<Vec<(String, std::sync::Arc<EnvelopeLayout>)>>;

/// [`EnvelopeLayout`] of a native run at `run_shape` (its true `(h, t)`) inside `cases` (the
/// class's admitted heights), cached (at most the envelopes' `(h, t)` pairs a process). Built on a
/// scratch builder: the native rounds hinted from arena 0 ([`super::whir_chain::RoundStorage`]),
/// placed by [`ChainWiresOwned::from_native_with`] with every dead cell hinted from arena 1, then
/// each canonical cell traced back to its hint. Refuses a placement that drops or repeats a native
/// word (every proof word lands in exactly one live slot).
pub(crate) fn envelope_layout(
    run_shape: &super::whir_chain::ChainShape,
    cases: &[(usize, ChainCase)],
) -> Result<std::sync::Arc<EnvelopeLayout>, String> {
    static CACHE: std::sync::OnceLock<LayoutCache> = std::sync::OnceLock::new();
    let key = format!("{run_shape:?}|{cases:?}");
    let cache = CACHE.get_or_init(Default::default);
    if let Some((_, l)) = cache
        .lock()
        .map_err(|_| "route 2 envelope: the layout cache")?
        .iter()
        .find(|(k, _)| *k == key)
    {
        return Ok(l.clone());
    }
    let native_words = super::whir_chain::RoundStorage::words(run_shape);
    let mut b = LfmBuilder::new();
    let native = b.declare_arena(native_words);
    let dead_arena = b.declare_arena(1 << 20);
    let storage = super::whir_chain::RoundStorage::hint(&mut b, native, 0, run_shape);
    let (current, next) = storage.openings();
    let rounds = storage.wires(&current, &next);
    let mut dead = DeadCells::Hinted {
        arena: dead_arena,
        at: 0,
        kinds: Vec::new(),
        slots: Vec::new(),
        asserted: true,
    };
    let owned = ChainWiresOwned::from_native_with(&mut b, &rounds, run_shape, cases, &mut dead)?;
    let DeadCells::Hinted {
        slots: dead_slots,
        kinds: dead_kinds,
        ..
    } = dead
    else {
        unreachable!("hinted dead cells")
    };
    let mut source = std::collections::HashMap::new();
    for i in b.instrs() {
        if let super::instr::Instr::Hint {
            arena, index, out, ..
        } = i
        {
            source.insert(*out, (*arena == native, *index));
        }
    }
    let mut used = vec![false; native_words as usize];
    let slots = owned
        .cells()
        .iter()
        .map(|c| match source.get(&c.addr()) {
            Some(&(true, i)) => {
                let u = &mut used[i as usize];
                if *u {
                    return Err(format!("route 2 envelope: native word {i} placed twice"));
                }
                *u = true;
                Ok(EnvelopeSlot::Native(i))
            }
            Some(&(false, j)) => Ok(EnvelopeSlot::Dead(
                dead_slots[j as usize],
                dead_kinds[j as usize],
            )),
            None => Err("route 2 envelope: a cell that is not a hint".to_string()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(i) = used.iter().position(|u| !u) {
        return Err(format!("route 2 envelope: native word {i} has no slot"));
    }
    let layout = std::sync::Arc::new(EnvelopeLayout {
        template: owned,
        slots,
    });
    cache
        .lock()
        .map_err(|_| "route 2 envelope: the layout cache")?
        .push((key, layout.clone()));
    Ok(layout)
}

/// A class's envelope layout for the leaf: the layout at the class's widest `(h, t)` (`shape_at`:
/// the chain shape at a height; `polys`: the class's admitted counts). Its template's dims are the
/// envelope's at every admitted `(h, t)` (refused otherwise, so the arena a variable group takes is
/// a class constant).
pub(crate) fn envelope_of(
    shape_at: &dyn Fn(usize) -> super::whir_chain::ChainShape,
    cases: &[(usize, ChainCase)],
    polys: std::ops::RangeInclusive<usize>,
) -> Result<std::sync::Arc<EnvelopeLayout>, String> {
    let (h_max, _) = cases.last().ok_or("route 2 envelope: no admitted height")?;
    let widest = envelope_layout(&run_shape_at(&shape_at(*h_max), *polys.end()), cases)?;
    let dims = widest.template.dims();
    for &(h, _) in cases {
        for t in polys.clone() {
            let l = envelope_layout(&run_shape_at(&shape_at(h), t), cases)?;
            if l.template.dims() != dims {
                return Err(format!(
                    "route 2 envelope: ({h}, {t})'s dims are not the envelope's"
                ));
            }
        }
    }
    Ok(widest)
}

/// The leaf's side of the arena layout: a variable group's chain wires hinted at the envelope's
/// fixed offsets (`at` advances by the class constant [`EnvelopeLayout::words`]), every slot a
/// witness cell, in the canonical order the packer ([`push_envelope_chain`]) writes.
pub(crate) fn hint_envelope(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    layout: &EnvelopeLayout,
) -> ChainWiresOwned {
    layout.template.walk(
        &mut |_| {
            let c = b.hint_word(arena, *at);
            *at += 1;
            c
        },
        &mut Vec::new(),
    )
}

/// The packer's side: a native run's round words (`native`, as
/// [`super::whir_chain::try_push_round_words`] wrote them, without the run's final value) placed at
/// the envelope's slots (`layout` at that run's `(h, t)`); every dead slot zero.
pub(crate) fn push_envelope_chain(
    words: &mut Vec<super::word::LfmWord>,
    native: &[super::word::LfmWord],
    layout: &EnvelopeLayout,
) -> Result<(), String> {
    for slot in &layout.slots {
        words.push(match *slot {
            EnvelopeSlot::Native(i) => *native
                .get(i as usize)
                .ok_or("route 2 envelope: a native word past the run")?,
            EnvelopeSlot::Dead(..) => [FE::zero(); 4],
        });
    }
    Ok(())
}

/// A junk word of a dead cell's kind (the junk tests and the `chain-env-dead-b` fault): a felt's
/// lane 0, an extension's three lanes, a digest word's four `u32` lanes.
#[cfg(any(test, feature = "r2-fault"))]
pub(crate) fn dead_junk(kind: DeadKind, i: u64) -> super::word::LfmWord {
    let x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD00D;
    match kind {
        DeadKind::Felt => super::word::base_word(FE::from(x >> 3)),
        DeadKind::Ext => [
            FE::from(x >> 11),
            FE::from(x ^ 0xA5A5),
            FE::from(x.wrapping_add(7)),
            FE::zero(),
        ],
        DeadKind::Word => core::array::from_fn(|l| FE::from((x >> (8 * l)) & 0xFFFF_FFFF)),
    }
}

/// TEST FAULT (feature `r2-fault`; MUST NOT EXIST IN ANY PR): the class (a) asserts dropped by the
/// packer / arena layout's factorial arms (`chain-env-dead-a-index-noassert`: round 0's dead index
/// messages' `(1 - live)·v = 0`; `chain-env-dead-a-tail-noassert`: the tail's). Returns (index,
/// tail) mutations.
#[cfg(feature = "r2-fault")]
pub(crate) fn r2_fault_dead_a() -> (IndexMutation, TailMutation) {
    match r2_fault_word().as_deref() {
        Some("chain-env-dead-a-index-noassert") => {
            (IndexMutation::NoDeadZero, TailMutation::Honest)
        }
        Some("chain-env-dead-a-tail-noassert") => (IndexMutation::Honest, TailMutation::NoDeadZero),
        _ => (IndexMutation::Honest, TailMutation::Honest),
    }
}

/// B7a's native-order data point of a bounded chain at the per-block `(h, t)` (`shape`): round 0's
/// data challenges, its index challenges, round 1's, the optional round's where this `h` has it,
/// the final round's and the tail's live ones; the layout weight's `at`.
pub(crate) fn native_point_of(out: &ChainOut, shape: &super::whir_chain::ChainShape) -> Vec<Ext> {
    let rf = (0..shape.rounds())
        .find(|&r| shape.final_vars_at(r).is_some())
        .expect("a final round");
    let v: usize = shape.schedule[rf + 1..].iter().sum();
    let mut at: Vec<Ext> = out.data0.clone();
    at.extend_from_slice(&out.rho[..shape.index_vars()]);
    if rf > 1 {
        at.extend_from_slice(&out.first.alphas);
    }
    if rf == 3 {
        at.extend_from_slice(&out.optional.alphas);
    }
    at.extend_from_slice(&out.final_alphas);
    at.extend_from_slice(&out.tail.point[..v]);
    assert_eq!(at.len(), shape.chain_vars(), "the chain's variables");
    at
}

/// A test-only deviation of [`emit_data_row`] (review R-ROUTE2-CHAIN H2's mutants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum DataRowMutation {
    Honest,
    /// The optional round's challenges taken whatever its activity (no shift where it is inert).
    OptionalUngated,
    /// The tail's dead challenges kept (no gate by `v`).
    TailUngated,
    /// [`emit_at_table_at_data`]'s rows past `t` not zeroed.
    RowsUngated,
    /// [`emit_eq_row`]'s factors past `h` not forced to one (review R-ROUTE2-H1-CLOSING L1).
    EqUngated,
}

/// Review R-ROUTE2-DESC-LEAF H1 (CHAIN H2's data point): the bounded chain's data point at the
/// DATA `h`, LEFT-aligned in [`OPENING_STACK_CAP`] slots. Natively ([`native_point_of`] minus
/// round 0's index coordinates) it is round 0's `k0` data challenges, round 1's, the optional
/// round's where `h` has it, the final round's and the tail's first `v`; here every slot is read
/// from the chain's FIXED slots: positions past round 1 are the optional layout's or the inert
/// layout's by the optional round's activity (`setup`'s, from `h`'s one-hot), a tail challenge
/// gated to zero unless `v > j` (`v` by its one-hot), so the row is zero past `h`. `live[q]` is
/// `[h > q]` (`None`: live at every admitted `h`). Nothing reads `(h, t)` from Rust: the admitted
/// heights' cases only fix the slot counts, checked at emission against each case's native
/// point length.
pub(crate) struct DataRow {
    pub(crate) row: Vec<Ext>,
    pub(crate) live: Vec<Option<Felt>>,
}

/// A bounded chain's data challenges at their fixed slots (what [`emit_data_row`] reads): round
/// 0's data ones, round 1's, the optional round's (its draws whatever its activity), the final
/// round's and the tail's ([`TAIL_SLOTS`]).
pub(crate) struct DataSlots<'a> {
    pub(crate) data0: &'a [Ext],
    pub(crate) first: &'a [Ext],
    pub(crate) optional: &'a [Ext],
    pub(crate) final_alphas: &'a [Ext],
    pub(crate) tail: &'a [Ext],
}

impl<'a> DataSlots<'a> {
    /// The slots of a bounded chain's output.
    pub(crate) fn of(out: &'a ChainOut) -> Self {
        Self {
            data0: &out.data0,
            first: &out.first.alphas,
            optional: &out.optional.alphas,
            final_alphas: &out.final_alphas,
            tail: &out.tail.point,
        }
    }
}

/// [`DataRow`] of a bounded chain's slots under `setup` (from `h_onehot` over `cases`).
pub(crate) fn emit_data_row(
    b: &mut LfmBuilder,
    out: &DataSlots<'_>,
    setup: &ChainSetup,
    h_onehot: &[(usize, Felt)],
    cases: &[(usize, ChainCase)],
    mutation: DataRowMutation,
) -> DataRow {
    use super::builder::Bit;
    let width = OPENING_STACK_CAP;
    let first_active = setup.first_active();
    let opt = setup.optional_active();
    let (f, o, k) = (out.first.len(), out.optional.len(), setup.final_messages());
    assert_eq!(out.data0.len(), R0_DATA_MESSAGES, "round 0's data slots");
    assert_eq!(out.final_alphas.len(), k, "the final round's slots");
    assert_eq!(out.tail.len(), TAIL_SLOTS, "the tail's slots");
    // Emission: at every admitted `h` the native data point is `k0 + f + [opt]·o + k + v = h`
    // coordinates in this order, the optional round live exactly where `setup` says.
    for &(h, _) in h_onehot {
        let (_, c) = cases
            .iter()
            .find(|(x, _)| *x == h)
            .expect("a case an admitted height");
        let (rf, v) = c.final_at.expect("a final round");
        let has_opt = c.site_round(Site::Optional).is_some();
        assert_eq!(has_opt, rf == 3, "h {h}: the optional round is round 3's");
        assert!(has_opt || opt.is_some(), "h {h}: inert where always live");
        let has_first = c.site_round(Site::First).is_some();
        assert_eq!(has_first, rf > 1, "h {h}: round 1 is a successor");
        assert!(
            has_first || first_active.is_some(),
            "h {h}: inert where always live"
        );
        assert!(v <= TAIL_SLOTS, "h {h}: the tail's slots");
        assert_eq!(c.schedule[0], R0_DATA_MESSAGES, "h {h}: round 0's data");
        assert_eq!(
            R0_DATA_MESSAGES + usize::from(has_first) * f + usize::from(has_opt) * o + k + v,
            h,
            "h {h}: the native data point's length"
        );
    }
    let zero = b.ext_const(&FEE::zero());
    let zero_f = b.felt_const(FE::zero());
    // `[v > j]` per tail slot (no gate where every admitted `v` covers it).
    let v_oh = &setup.fin.v_onehot;
    let tail: Vec<Ext> = out
        .tail
        .iter()
        .enumerate()
        .map(|(j, &a)| {
            let covering: Vec<Felt> = v_oh
                .iter()
                .filter(|&&(v, _)| v > j)
                .map(|&(_, c)| c)
                .collect();
            if covering.len() == v_oh.len() || mutation == DataRowMutation::TailUngated {
                a
            } else {
                let live = covering.iter().fold(zero_f, |acc, &c| b.add(acc, c));
                b.emul_base(a, live)
            }
        })
        .collect();
    let head: Vec<Ext> = out.data0.iter().chain(out.first).copied().collect();
    let mut with_opt = head.clone();
    with_opt.extend_from_slice(out.optional);
    with_opt.extend_from_slice(out.final_alphas);
    with_opt.extend_from_slice(&tail);
    let mut inert = head;
    inert.extend_from_slice(out.final_alphas);
    inert.extend_from_slice(&tail);
    assert!(
        with_opt.len() <= width,
        "the optional layout within the cap"
    );
    with_opt.resize(width, zero);
    inert.resize(width, zero);
    let early = first_active.map(|_| {
        let mut row = out.data0.to_vec();
        row.extend_from_slice(out.final_alphas);
        row.extend_from_slice(&tail);
        row.resize(width, zero);
        row
    });
    let row = (0..width)
        .map(|q| {
            let (x1, x0) = (with_opt[q], inert[q]);
            let late = match opt {
                _ if x1.addr() == x0.addr() => x1,
                None => x1,
                Some(_) if mutation == DataRowMutation::OptionalUngated => x1,
                Some(a) => b
                    .select(Bit(a.addr()), x0.as_cell(), x1.as_cell())
                    .0
                    .as_ext(),
            };
            match (first_active, &early) {
                (Some(a), Some(row)) if row[q].addr() != late.addr() => b
                    .select(Bit(a.addr()), row[q].as_cell(), late.as_cell())
                    .0
                    .as_ext(),
                _ => late,
            }
        })
        .collect();
    let live = (0..width)
        .map(|q| {
            let covering: Vec<Felt> = h_onehot
                .iter()
                .filter(|&&(h, _)| h > q)
                .map(|&(_, c)| c)
                .collect();
            (covering.len() < h_onehot.len())
                .then(|| covering.iter().fold(zero_f, |acc, &c| b.add(acc, c)))
        })
        .collect();
    DataRow { row, live }
}

/// Review R-ROUTE2-DESC-LEAF H1: `eq(z, data)` at the DATA `h` (natively
/// `emit_eq_eval(ood_point(z₀, h), data)`): `Π_q eq(z_q, row_q)` over the row's slots, a slot at
/// or past `h` contributing the factor one (`[h > q]` selects it). `point` is `z₀^(2^q)` for `q`
/// below the widest admitted `h` (the commit-OOD entry's); a shorter point is padded with zeros
/// (read only under a dead `[h > q]`).
pub(crate) fn emit_eq_row(
    b: &mut LfmBuilder,
    point: &[Ext],
    row: &DataRow,
    mutation: DataRowMutation,
) -> Ext {
    use super::builder::Bit;
    let one = b.ext_const(&FEE::one());
    let zero = b.ext_const(&FEE::zero());
    let mut acc = one;
    for (q, (&x, live)) in row.row.iter().zip(&row.live).enumerate() {
        let p = match point.get(q) {
            Some(&p) => p,
            None => {
                assert!(
                    live.is_some(),
                    "slot {q}: live at every height, past the point"
                );
                zero
            }
        };
        let f = super::whir_poly::emit_eq_eval(b, &[p], &[x]);
        let f = match live {
            Some(l) if mutation != DataRowMutation::EqUngated => b
                .select(Bit(l.addr()), one.as_cell(), f.as_cell())
                .0
                .as_ext(),
            _ => f,
        };
        acc = b.emul(acc, f);
    }
    acc
}

/// The widest final polynomial a group sends (`v ≤ 9`, the format's final threshold).
pub(crate) const FINAL_MAX_VALUES: usize = 512;

/// A test-only deviation of [`emit_final_hash`] / [`emit_final_draws`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum FinalMutation {
    Honest,
    /// The squeeze's last block without the nonce (block_len 32).
    NoNonceInQueries,
    /// The work seed over the segment with the nonce (block_len 40).
    NonceBeforeSeed,
    /// No work check.
    NoWork,
    /// The widest message's length whatever `L`.
    FixedLength,
    /// The transcript after every reserved draw (Q = 46) whatever the live count.
    LastSnapshot,
    /// The values not tiled (read at the widest `v` whatever `v`).
    NoTiling,
    /// A draw past the live `Q`: its encoding check not gated.
    UngatedDeadQuery,
}

/// D-ROUTE2-OPENINGS piece 6 (final hash and work): the final round's `L = 2^v` sent values
/// (`L` data, one of 64 / 128 / 256 / 512 by `l_onehot`) absorbed after the last sumcheck draw,
/// the query grind, and the squeeze the query positions read. The segment is the 32-byte seed
/// (the reversed digest of the last draw) then `24·L` value bytes: `3L/8` full blocks and a 32-byte
/// last block. The full blocks are chained once to the widest `L` (block 0 carries
/// `CHUNK_START`); the chaining value after `3L/8` blocks and the last block's two live words are
/// selected by `L`; the work seed is that block finalized at `block_len` 32, the query squeeze the
/// same block with the eight nonce bytes at 40 (both `CHUNK_END | ROOT`). Values past `L` are
/// normalized to zero (class (a): dead compressions hash them). `tr` must be post-squeeze; it
/// leaves at the query squeeze (buffer full, cursor 0). Returns the work seed.
pub(crate) fn emit_final_hash(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    values: &[Ext],
    l_onehot: &[(usize, Felt)],
    nonce: Felt,
    grind: u8,
    mutation: FinalMutation,
) -> (super::edsl::WrapDigest, Vec<Ext>) {
    use super::builder::{B3Block, B3Cv, Bit, Cell};
    use crypto::hash::blake3::chain;
    assert_eq!(values.len(), FINAL_MAX_VALUES, "the widest message's slots");
    let seed = tr
        .squeezed_halves()
        .expect("the final message follows a draw");
    let zero_ext = b.ext_const(&FEE::zero());
    let zero = b.felt_const(FE::zero());
    // live_j = Σ_{L > j} [L]: a value slot is live iff some admitted L covers it.
    let mut halves: Vec<Felt> = seed.clone();
    let mut normalized = Vec::with_capacity(values.len());
    for (j, v) in values.iter().enumerate() {
        let covering: Vec<Felt> = l_onehot
            .iter()
            .filter(|&&(l, _)| l > j)
            .map(|&(_, s)| s)
            .collect();
        let v = if covering.len() == l_onehot.len() {
            *v
        } else if covering.is_empty() {
            zero_ext
        } else {
            let live = covering[1..]
                .iter()
                .fold(covering[0], |acc, &x| b.add(acc, x));
            b.select(Bit(live.addr()), zero_ext.as_cell(), v.as_cell())
                .0
                .as_ext()
        };
        normalized.push(v);
        let lanes = b.unpack(v.as_cell());
        for c in &lanes[..crate::tables::types::EXT_DEGREE] {
            halves.extend(super::transcript_replay::felt_be_halves(b, *c));
        }
    }
    let lmax = l_onehot.iter().map(|&(l, _)| l).max().expect("an L");
    let cases: Vec<(usize, Felt)> = if mutation == FinalMutation::FixedLength {
        let one = b.felt_const(FE::one());
        vec![(lmax, one)]
    } else {
        l_onehot.to_vec()
    };
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        // The BLAKE3 chain's zero word below is not built under BLAKE2b.
        let _ = zero;
        let work_seed = final_hash_b2(b, tr, &halves, &cases, nonce, grind, mutation);
        return (work_seed, normalized);
    }
    #[allow(unreachable_code)]
    let full = |l: usize| 3 * l / 8;
    let word = |b: &mut LfmBuilder, at: usize| {
        b.pack_word([halves[at], halves[at + 1], halves[at + 2], halves[at + 3]])
    };
    // The chain over the widest message's full blocks.
    let mut cv: Vec<Option<[Cell; 2]>> = vec![None];
    for k in 0..full(lmax) {
        let block: [Cell; 4] = core::array::from_fn(|w| word(b, 16 * k + 4 * w));
        let flags = chain::block_flags(k, full(lmax) + 1);
        let start = match cv[k] {
            None => B3Cv::Iv,
            Some(w) => B3Cv::Words(w),
        };
        let out = b.b3_compress(
            start,
            B3Block::Lanes(block),
            chain::BLOCK_LEN as u8,
            flags as u8,
        );
        cv.push(Some(out));
    }
    // The selected prefix and last block's two live words.
    let pick = |b: &mut LfmBuilder, cands: Vec<Cell>| -> Cell {
        cases[1..]
            .iter()
            .zip(&cands[1..])
            .fold(cands[0], |acc, (&(_, s), &c)| {
                b.select(Bit(s.addr()), acc, c).0
            })
    };
    let cv_words = |k: usize| cv[k].expect("a final message is longer than one block");
    let prefix: [Cell; 2] = core::array::from_fn(|w| {
        let cands = cases.iter().map(|&(l, _)| cv_words(full(l))[w]).collect();
        pick(b, cands)
    });
    let last: [Cell; 2] = core::array::from_fn(|w| {
        let cands = cases
            .iter()
            .map(|&(l, _)| word(b, 16 * full(l) + 4 * w))
            .collect();
        pick(b, cands)
    });
    let zero_word = b.pack_word([zero; 4]);
    let nb = super::transcript_replay::felt_be_halves(b, nonce);
    let nonce_word = b.pack_word([nb[0], nb[1], zero, zero]);
    let flags = chain::block_flags(1, 2) as u8;
    let (seed_block, seed_len) = if mutation == FinalMutation::NonceBeforeSeed {
        ([last[0], last[1], nonce_word, zero_word], 40)
    } else {
        ([last[0], last[1], zero_word, zero_word], 32)
    };
    let work_seed = b.b3_compress(
        B3Cv::Words(prefix),
        B3Block::Lanes(seed_block),
        seed_len,
        flags,
    );
    let work_seed = super::edsl::WrapDigest::from_pair(work_seed[0], work_seed[1]);
    if mutation != FinalMutation::NoWork {
        super::epoch::emit_grinding_check(b, work_seed, nonce, grind);
    }
    let (query_block, query_len) = if mutation == FinalMutation::NoNonceInQueries {
        ([last[0], last[1], zero_word, zero_word], 32)
    } else {
        ([last[0], last[1], nonce_word, zero_word], 40)
    };
    let (plain, rev) = b.b3_compress_rev(
        B3Cv::Words(prefix),
        B3Block::Lanes(query_block),
        query_len,
        flags,
    );
    let mut next = Vec::with_capacity(8);
    for w in rev {
        next.extend_from_slice(&b.unpack(w));
    }
    *tr = WhirTranscript::from_squeezed_state(super::transcript_replay::SqueezedState {
        halves: next,
        buf: Some(super::edsl::WrapDigest::from_pair(plain[0], plain[1])),
        out_pos: 0,
    });
    (work_seed, normalized)
}

/// [`emit_final_hash`] under BLAKE2b: `halves` is the segment (the post-squeeze state's
/// [`super::transcript_replay::POST_SQUEEZE_HALVES`] halves, then every value slot's big-endian
/// coordinates, dead slots zero), `cases` the live `L`'s one-hot. The segment's length at `L` is
/// `S + 8·EXT_DEGREE·L` (`S` the post-squeeze bytes: 40 + 32L at 160 bits); its full 128-byte blocks
/// are chained once to the widest `L` (interior counters `128(k + 1)` whatever `L`); per admitted
/// `L` the last block (its live halves, zeros past them) is finalized twice at the program-constant
/// counters `len(L)` (the work seed: `state()`'s 32 bytes) and `len(L) + 8` (the nonce's eight
/// big-endian bytes appended: the query squeeze, its carried tail and its reversal), and each output
/// is selected by `L` (the counter is a constant a case, so one final a case: four `L`s, eight
/// compressions; a data counter would make it two). Leaves `tr` at the query squeeze (buffer full,
/// cursor 0). Returns the work seed.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
fn final_hash_b2(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    halves: &[Felt],
    cases: &[(usize, Felt)],
    nonce: Felt,
    grind: u8,
    mutation: FinalMutation,
) -> super::edsl::WrapDigest {
    use super::builder::{B2Cv, B2Half, Bit, Cell};
    use super::edsl::B2_OUTLEN;
    use super::transcript_replay::POST_SQUEEZE_HALVES;
    const BLOCK_HALVES: usize = super::blake2b_lean::BLOCK_BYTES / 4;
    let per = 2 * crate::tables::types::EXT_DEGREE;
    let len_halves = |l: usize| POST_SQUEEZE_HALVES + per * l;
    // Full blocks before the last (a full last block stays pending: the final is never empty).
    let full = |l: usize| (len_halves(l) - 1) / BLOCK_HALVES;
    let zero = b.felt_const(FE::zero());
    let pack = |b: &mut LfmBuilder, hs: &[Felt]| -> [B2Half; 2] {
        let lane = |i: usize| hs.get(i).copied().unwrap_or(zero);
        let w: [Cell; 8] = core::array::from_fn(|k| {
            b.pack_word([
                lane(4 * k),
                lane(4 * k + 1),
                lane(4 * k + 2),
                lane(4 * k + 3),
            ])
        });
        [
            B2Half::Lanes([w[0], w[1], w[2], w[3]]),
            B2Half::Lanes([w[4], w[5], w[6], w[7]]),
        ]
    };
    let lmax = cases.iter().map(|&(l, _)| l).max().expect("an L");
    let mut cvs: Vec<B2Cv> = vec![B2Cv::Iv];
    for k in 0..full(lmax) {
        let block = pack(b, &halves[BLOCK_HALVES * k..BLOCK_HALVES * (k + 1)]);
        let o = b.b2_compress(
            B2_OUTLEN,
            cvs[k],
            block,
            (4 * BLOCK_HALVES * (k + 1)) as u64,
            false,
            false,
            false,
        );
        cvs.push(B2Cv::Words(o.words));
    }
    let nb = super::transcript_replay::felt_be_halves(b, nonce);
    let mut seeds = Vec::with_capacity(cases.len());
    let mut squeezes = Vec::with_capacity(cases.len());
    for &(l, _) in cases {
        let (at, end) = (BLOCK_HALVES * full(l), len_halves(l));
        let live = &halves[at..end];
        let with_nonce: Vec<Felt> = live.iter().copied().chain(nb).collect();
        let t = (4 * end) as u64;
        let (seed_halves, seed_t) = if mutation == FinalMutation::NonceBeforeSeed {
            (with_nonce.as_slice(), t + 8)
        } else {
            (live, t)
        };
        let block = pack(b, seed_halves);
        let o = b.b2_compress(B2_OUTLEN, cvs[full(l)], block, seed_t, true, false, false);
        seeds.push(super::edsl::b2_digest32(&o));
        let (query_halves, query_t) = if mutation == FinalMutation::NoNonceInQueries {
            (live, t)
        } else {
            (with_nonce.as_slice(), t + 8)
        };
        let block = pack(b, query_halves);
        let o = b.b2_compress(
            B2_OUTLEN,
            cvs[full(l)],
            block,
            query_t,
            true,
            B2_OUTLEN == 40,
            true,
        );
        squeezes.push(o);
    }
    // Each output selected by `L` (arm 0 kept unless a later case's bit is set).
    let pick = |b: &mut LfmBuilder, cands: Vec<Cell>| -> Cell {
        cases[1..]
            .iter()
            .zip(&cands[1..])
            .fold(cands[0], |acc, (&(_, s), &c)| {
                b.select(Bit(s.addr()), acc, c).0
            })
    };
    let pick_digest = |b: &mut LfmBuilder, ds: Vec<Vec<Cell>>| -> Vec<Cell> {
        (0..ds[0].len())
            .map(|w| pick(b, ds.iter().map(|d| d[w]).collect()))
            .collect()
    };
    let work_seed = super::edsl::WrapDigest::from_cells(&pick_digest(
        b,
        seeds.iter().map(|d| d.cells().to_vec()).collect(),
    ));
    if mutation != FinalMutation::NoWork {
        super::epoch::emit_grinding_check(b, work_seed, nonce, grind);
    }
    let plain = pick_digest(b, squeezes.iter().map(|o| o.words[..2].to_vec()).collect());
    let rev = pick_digest(
        b,
        squeezes
            .iter()
            .map(|o| o.rev.expect("requested").to_vec())
            .collect(),
    );
    // The post-squeeze segment: the carried tail's two lanes (`blake2b-320`), then the reversal.
    let mut next = Vec::with_capacity(POST_SQUEEZE_HALVES);
    if B2_OUTLEN == 40 {
        let tail = pick(
            b,
            squeezes
                .iter()
                .map(|o| o.tail.expect("a 40-byte squeeze's tail"))
                .collect(),
        );
        next.extend_from_slice(&b.unpack(tail)[..2]);
    }
    for w in rev {
        next.extend_from_slice(&b.unpack(w));
    }
    *tr = WhirTranscript::from_squeezed_state(super::transcript_replay::SqueezedState {
        halves: next,
        buf: Some(super::edsl::WrapDigest::from_cells(&plain)),
        out_pos: 0,
    });
    work_seed
}

/// D-ROUTE2-OPENINGS piece 6 (final draws): the final round's positions when `Q` is data (39 or
/// 46 by `q_onehot`): the widest count is drawn (each one candidate, `width` low bits), and the
/// transcript is left at the snapshot after the live count's last draw (its squeezed halves
/// selected; the next operation, the tail's first sumcheck append, absorbs). Every draw past the
/// live count is dead: its checks are gated by the caller.
pub(crate) fn emit_final_draws(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    q_onehot: &[(usize, Felt)],
    width: usize,
    mutation: FinalMutation,
) -> Vec<Vec<super::builder::Bit>> {
    use super::builder::Bit;
    let qmax = q_onehot.iter().map(|&(q, _)| q).max().expect("a Q");
    let mut snapshots: Vec<(Felt, Vec<Felt>)> = Vec::new();
    let mut bits = Vec::with_capacity(qmax);
    for j in 0..qmax {
        bits.push(tr.sample_u64_pow2(b, width));
        if let Some(&(_, s)) = q_onehot.iter().find(|&&(q, _)| q == j + 1) {
            let h = tr
                .squeezed_halves()
                .expect("a draw leaves the reversed digest as the segment");
            snapshots.push((s, h));
        }
    }
    let (_, last) = snapshots.last().expect("the widest count").clone();
    let halves = if mutation == FinalMutation::LastSnapshot {
        last
    } else {
        (0..super::transcript_replay::POST_SQUEEZE_HALVES)
            .map(|i| {
                snapshots[1..]
                    .iter()
                    .fold(snapshots[0].1[i], |acc, (s, h)| {
                        Felt(
                            b.select(Bit(s.addr()), acc.as_cell(), h[i].as_cell())
                                .0
                                .addr(),
                        )
                    })
            })
            .collect()
    };
    *tr = WhirTranscript::from_squeezed_halves(halves);
    bits
}

/// The one-hot of `key(h)` over its values from `h`'s one-hot (`Σ_{h: key(h) = x} [h]`), by
/// increasing `x`; heights where `key` is `None` contribute nothing.
pub(crate) fn emit_grouped_onehot(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    key: impl Fn(usize) -> Option<usize>,
) -> Vec<(usize, Felt)> {
    let mut out: Vec<(usize, Felt)> = Vec::new();
    for &(h, sel) in h_onehot {
        let Some(x) = key(h) else { continue };
        match out.iter_mut().find(|(k, _)| *k == x) {
            Some((_, acc)) => *acc = b.add(*acc, sel),
            None => out.push((x, sel)),
        }
    }
    out.sort_by_key(|&(x, _)| x);
    out
}

/// D-ROUTE2-OPENINGS piece 7: the final round's wires at the widest shape: the 512 value slots,
/// the query nonce, and per reserved query (46) its 16-extension block and `p_max` siblings.
pub(crate) struct FinalWires<'a> {
    pub values: &'a [Ext],
    pub nonce: Felt,
    pub blocks: &'a [Vec<Ext>],
    pub siblings: &'a [Vec<super::edsl::WrapDigest>],
}

/// The per-group part of [`emit_final_body`]: the final site's path setup and point factors
/// (piece 4b), the `L`, `v` and `Q` one-hots and the widths.
pub(crate) struct FinalSetup {
    path: SitePathSetup,
    early_path: Option<SitePathSetup>,
    fx: Vec<Felt>,
    fy: Vec<Felt>,
    pub(crate) l_onehot: Vec<(usize, Felt)>,
    pub(crate) v_onehot: Vec<(usize, Felt)>,
    q_onehot: Vec<(usize, Felt)>,
    width: usize,
    k: usize,
    grind: usize,
}

/// [`FinalSetup`] from each admitted `(h, case)` and `h`'s one-hot (the final round at every `h`).
pub(crate) fn emit_final_setup(
    b: &mut LfmBuilder,
    h_onehot: &[(usize, Felt)],
    cases: &[(usize, ChainCase)],
    grind: usize,
) -> FinalSetup {
    let at = |h: usize| {
        let (_, c) = cases.iter().find(|(x, _)| *x == h)?;
        let (r, v) = c.final_at?;
        Some((c, r, v))
    };
    let mut k = None;
    let mut width = 0;
    for &(h, _) in h_onehot {
        let (c, r, _) = at(h).expect("a final round at every admitted height");
        assert!(*k.get_or_insert(c.schedule[r]) == c.schedule[r], "one k");
        // Review R-ROUTE2-CHAIN L4: the inert-round restore and the final-draw snapshot drop the
        // squeeze buffer (`from_squeezed_halves`), equal to native only because the final round's
        // first message absorbs next.
        assert!(
            c.schedule[r] >= 1,
            "the final round absorbs at least one message"
        );
        width = width.max(c.depth(r));
    }
    let later = |r: usize| (r > 1).then_some(r);
    let cap = site_cap(cases, |c| c.final_at.and_then(|(r, _)| later(r)));
    let path = emit_site_path_setup(
        b,
        h_onehot,
        |h| at(h).and_then(|(c, r, _)| later(r).map(|r| c.depth(r))),
        cap,
        SitePathMutation::Honest,
    );
    let early = |r: usize| (r == 1).then_some(r);
    let early_path = cases
        .iter()
        .any(|(_, c)| c.final_at.is_some_and(|(r, _)| r == 1))
        .then(|| {
            emit_site_path_setup(
                b,
                h_onehot,
                |h| at(h).and_then(|(c, r, _)| early(r).map(|r| c.depth(r))),
                site_cap(cases, |c| c.final_at.and_then(|(r, _)| early(r))),
                SitePathMutation::Honest,
            )
        });
    let fx = emit_site_factors(
        b,
        h_onehot,
        |h| at(h).map(|(c, r, _)| (c.depth(r), c.domain_log[r])),
        width,
        true,
        FactorMutation::Honest,
    );
    let fy = emit_site_factors(
        b,
        h_onehot,
        |h| at(h).map(|(c, r, _)| (c.depth(r), c.depth(r))),
        width,
        false,
        FactorMutation::Honest,
    );
    let l_onehot = emit_grouped_onehot(b, h_onehot, |h| at(h).map(|(_, _, v)| 1 << v));
    let v_onehot = emit_grouped_onehot(b, h_onehot, |h| at(h).map(|(_, _, v)| v));
    let q_onehot = emit_grouped_onehot(b, h_onehot, |h| at(h).map(|(c, r, _)| c.queries[r]));
    FinalSetup {
        path,
        early_path,
        fx,
        fy,
        l_onehot,
        v_onehot,
        q_onehot,
        width,
        k: k.expect("a final round"),
        grind,
    }
}

/// The final values tiled to 512 slots: `T[j] = f[j >> (9 − v)]`, `v` by `v_onehot` (a select
/// chain where the candidates differ). `no_tiling` (a mutant) reads `f[j]` whatever `v`.
pub(crate) fn emit_tile_values(
    b: &mut LfmBuilder,
    values: &[Ext],
    v_onehot: &[(usize, Felt)],
    no_tiling: bool,
) -> Vec<Ext> {
    use super::builder::Bit;
    let vmax = 9usize;
    assert_eq!(values.len(), 1 << vmax);
    (0..1usize << vmax)
        .map(|j| {
            let idx = |v: usize| j >> (vmax - v);
            if no_tiling || v_onehot.iter().all(|&(v, _)| idx(v) == idx(v_onehot[0].0)) {
                return values[if no_tiling { j } else { idx(v_onehot[0].0) }];
            }
            v_onehot[1..]
                .iter()
                .fold(values[idx(v_onehot[0].0)], |acc, &(v, s)| {
                    b.select(Bit(s.addr()), acc.as_cell(), values[idx(v)].as_cell())
                        .0
                        .as_ext()
                })
        })
        .collect()
}

/// What the final round hands the tail: the normalized values (512 slots, zero past `L`), and
/// the tiled values' power coefficients (one max-width transform: zero above `2^v`).
pub(crate) struct FinalOut {
    pub values: Vec<Ext>,
    pub tiled: Vec<Ext>,
    pub coefficients: Vec<Ext>,
}

/// D-ROUTE2-OPENINGS piece 7 (final evaluation): the final round when `h` is data. The message,
/// work and positions (piece 6); the values TILED to 512 (`T[j] = f[j >> (9 − v)]`, `v` by the
/// one-hot: the added innermost variables cancel in the Möbius transform and the native
/// bit-reversed order puts the native coefficients at the same exponents, zeros above `2^v`), ONE
/// max-width transform; per reserved query the block's leaf, its path at the data depth, its fold
/// at `g_D^(−q)` and the check that it equals the encoding at `ω_d^q` (Horner over the 512
/// coefficients). A draw past the live `Q` is dead: its wires are normalized to zero and its
/// path and encoding checks gated.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_final_body(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    w: &FinalWires<'_>,
    setup: &FinalSetup,
    current: &super::merkle_cap::CapCells,
    early_current: Option<&super::merkle_cap::CapCells>,
    alphas: &[Ext],
    mutation: FinalMutation,
) -> FinalOut {
    use super::builder::Bit;
    use super::edsl::WrapDigest;
    use multilinear::whir::Domain;
    assert_eq!(alphas.len(), setup.k, "the final round's data challenges");
    let (_, values) = emit_final_hash(
        b,
        tr,
        w.values,
        &setup.l_onehot,
        w.nonce,
        setup.grind as u8,
        mutation,
    );
    let bits = emit_final_draws(b, tr, &setup.q_onehot, setup.width, mutation);
    let vmax = 9usize;
    let tiled = emit_tile_values(
        b,
        &values,
        &setup.v_onehot,
        mutation == FinalMutation::NoTiling,
    );
    let coefficients = super::whir_chain::emit_power_coefficients(b, &tiled, vmax);
    let fold = super::whir_fold::RoundFold::prepare(b, alphas);
    let strides =
        Domain::<crate::tables::types::GoldilocksField>::new(setup.k).expect("a two-adic domain");
    let zero_ext = b.ext_const(&FEE::zero());
    for (j, q) in bits.iter().enumerate() {
        let covering: Vec<Felt> = setup
            .q_onehot
            .iter()
            .filter(|&&(n, _)| n > j)
            .map(|&(_, s)| s)
            .collect();
        let live = (covering.len() < setup.q_onehot.len()).then(|| {
            covering[1..]
                .iter()
                .fold(covering[0], |acc, &x| b.add(acc, x))
        });
        let (block, sibs): (Vec<Ext>, Vec<WrapDigest>) = match live {
            None => (w.blocks[j].clone(), w.siblings[j].clone()),
            Some(l) => (
                w.blocks[j]
                    .iter()
                    .map(|&e| {
                        b.select(Bit(l.addr()), zero_ext.as_cell(), e.as_cell())
                            .0
                            .as_ext()
                    })
                    .collect(),
                w.siblings[j]
                    .iter()
                    .map(|n| {
                        select_digest(b, Bit(l.addr()), &vec![setup.path.zero_word; n.len()], n)
                    })
                    .collect(),
            ),
        };
        let leaf = super::whir_open::emit_block_leaf(b, super::whir_open::BlockValues::Ext(&block));
        let mut check_path = |path: &SitePathSetup, cap| {
            let levels = path.live.len();
            emit_site_path_gated(
                b,
                leaf,
                &q[..levels + path.cap],
                &sibs[..levels],
                path,
                cap,
                live,
                SitePathMutation::Honest,
            );
        };
        check_path(&setup.path, current);
        if let Some(path) = &setup.early_path {
            check_path(
                path,
                early_current.expect("round 0 authenticates the early final cap"),
            );
        }
        let x_inv = emit_point_at(b, q, &setup.fx);
        let folded = fold.fold_at(b, &block, &strides, x_inv);
        let y = emit_point_at(b, q, &setup.fy);
        let encoding = super::edsl::horner_ext(b, y.as_ext(), &coefficients);
        let diff = b.esub(folded, encoding);
        let diff = match live {
            Some(l) if mutation != FinalMutation::UngatedDeadQuery => b.emul_base(diff, l),
            _ => diff,
        };
        b.assert_eq_ext(diff, zero_ext);
    }
    FinalOut {
        values,
        tiled,
        coefficients,
    }
}

/// The tail's message slots and the minimum number of live messages.
pub(crate) const TAIL_SLOTS: usize = 9;
pub(crate) const TAIL_MIN: usize = 5;

/// A test-only deviation of [`emit_tail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum TailMutation {
    Honest,
    /// A dead message absorbed and drawn on (no state select).
    DeadAdvances,
    /// A dead message's values not asserted zero.
    NoDeadZero,
}

/// The tail's outputs: the residual and the MLE point over the tiled values (`TAIL_SLOTS`
/// coordinates: the live `v` challenges, then the dead slots' draws, which the tiling ignores).
pub(crate) struct Tail {
    pub claim: Ext,
    pub point: Vec<Ext>,
}

/// D-ROUTE2-OPENINGS piece 7 (tail replay): the `v` sumcheck messages after the final round when
/// `v` is data (5 through 9 by `v_onehot`): slots live at all heights run natively. Other slots
/// are live iff `v > j`
/// and runs speculatively, its residual and its whole post-squeeze state (buffer and cursor
/// included: the next operation may read it) selected by its liveness; a dead slot's values are
/// asserted zero (class (a): they are absorbed and folded speculatively). The MLE point is every
/// slot's challenge: the tiled values are constant along the coordinates past `v`.
pub(crate) fn emit_tail(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    claim: Ext,
    messages: &[Vec<Ext>],
    v_onehot: &[(usize, Felt)],
    mutation: TailMutation,
) -> Tail {
    use super::builder::Bit;
    use super::route2_counts::mux_squeezed_state;
    assert_eq!(messages.len(), TAIL_SLOTS, "the tail's slots");
    assert!(
        v_onehot
            .iter()
            .all(|&(v, _)| (TAIL_MIN..=TAIL_SLOTS).contains(&v)),
        "v within the tail's slots"
    );
    let zero = b.ext_const(&FEE::zero());
    let one_f = b.felt_const(FE::one());
    let mut claim = claim;
    let mut point = Vec::with_capacity(TAIL_SLOTS);
    for (j, values) in messages.iter().enumerate() {
        assert_eq!(values.len(), 2, "two extensions a message");
        let covering: Vec<Felt> = v_onehot
            .iter()
            .filter(|&&(v, _)| v > j)
            .map(|&(_, s)| s)
            .collect();
        if covering.len() == v_onehot.len() {
            for &v in values {
                tr.absorb_ext(b, v);
            }
            let c = tr.sample_ext(b);
            claim = super::whir_poly::emit_sumcheck_round(b, claim, values, c);
            point.push(c);
            continue;
        }
        let live = covering
            .iter()
            .fold(b.felt_const(FE::zero()), |acc, &x| b.add(acc, x));
        if mutation != TailMutation::NoDeadZero {
            let dead = b.sub(one_f, live);
            for &v in values {
                let z = b.emul_base(v, dead);
                b.assert_eq_ext(z, zero);
            }
        }
        let before = tr
            .squeezed_state()
            .expect("a tail message starts post-squeeze");
        for &v in values {
            tr.absorb_ext(b, v);
        }
        let c = tr.sample_ext(b);
        let after = tr.squeezed_state().expect("a draw squeezes");
        if mutation != TailMutation::DeadAdvances {
            *tr = WhirTranscript::from_squeezed_state(mux_squeezed_state(
                b,
                Bit(live.addr()),
                &before,
                &after,
            ));
        }
        let next = super::whir_poly::emit_sumcheck_round(b, claim, values, c);
        claim = b
            .select(Bit(live.addr()), claim.as_cell(), next.as_cell())
            .0
            .as_ext();
        // A dead slot's challenge stands in the MLE point as it is: the tiled values are constant
        // along every coordinate past v, so no filler is needed (the test shows the MLE equals
        // the native one at every v; a zero filler was measured not load-bearing).
        point.push(c);
    }
    Tail { claim, point }
}

/// Where a later claim's suffix of data challenges starts (D-ROUTE2-OPENINGS piece 7): after
/// round 0 (at round 1's slots), after round 1 (at the optional round's) or after the optional
/// round (at the final round's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SuffixStart {
    AfterRound0,
    AfterFirst,
    AfterOptional,
}

/// The data challenges after round 0 at their fixed slots: round 1 (4), the optional round (4,
/// live iff `opt`), the final round (4) and the tail (9, slot `j` live iff `v > j`), each with its
/// `(1 − α, 2α − 1)` prepared once (as the native shift weight prepares them).
pub(crate) struct SuffixSlots {
    prepared: Vec<(Ext, Ext)>,
    /// Per slot: its liveness (`None`: live at every admitted height).
    live: Vec<Option<Felt>>,
    first: Option<Felt>,
    opt: Option<Felt>,
}

/// The slot groups' sizes: round 1, optional, final, tail.
const SUFFIX_GROUPS: [usize; 4] = [4, 4, 4, TAIL_SLOTS];

/// [`SuffixSlots`] from the 21 slot challenges, the successor activity selectors
/// (`None`: always live) and the tail's `v` one-hot.
pub(crate) fn emit_suffix_slots(
    b: &mut LfmBuilder,
    alphas: &[Ext],
    first: Option<Felt>,
    opt: Option<Felt>,
    v_onehot: &[(usize, Felt)],
) -> SuffixSlots {
    assert_eq!(
        alphas.len(),
        SUFFIX_GROUPS.iter().sum::<usize>(),
        "21 slots"
    );
    let one = b.ext_const(&FEE::one());
    let prepared = alphas
        .iter()
        .map(|&a| {
            let low = b.esub(one, a);
            let slope = b.esub(a, low);
            (low, slope)
        })
        .collect();
    let mut live = Vec::with_capacity(alphas.len());
    live.extend([first; 4]);
    live.extend([opt; 4]);
    live.extend([None; 4]);
    for j in 0..TAIL_SLOTS {
        let covering: Vec<Felt> = v_onehot
            .iter()
            .filter(|&&(v, _)| v > j)
            .map(|&(_, s)| s)
            .collect();
        live.push((covering.len() < v_onehot.len()).then(|| {
            covering
                .iter()
                .fold(b.felt_const(FE::zero()), |acc, &x| b.add(acc, x))
        }));
    }
    SuffixSlots {
        prepared,
        live,
        first,
        opt,
    }
}

/// A test-only deviation of [`emit_suffix_eq`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum SuffixMutation {
    Honest,
    /// Every slot read at its live-optional position (no shift when the optional round is inert).
    NoShift,
    /// Dead slots' factors kept (no factor one).
    DeadFactors,
}

/// `eq(P, α_suffix)` for a claim entering at `start`, `P[i]` its point's `i`-th coordinate (an
/// OOD point's `z^(2^i)` or a shift claim's `y^(2^i)`, as many as the widest suffix): natively
/// `emit_eq_eval` / `emit_shift_weight` over `alphas[bound..]`. A slot's coordinate is `P` at
/// the slot's position in the live suffix. Each inactive successor is skipped using its
/// activity bit, and every dead slot contributes the factor one.
pub(crate) fn emit_suffix_eq(
    b: &mut LfmBuilder,
    powers: &[Ext],
    start: SuffixStart,
    slots: &SuffixSlots,
    mutation: SuffixMutation,
) -> Ext {
    use super::builder::Bit;
    let one = b.ext_const(&FEE::one());
    let first_group = match start {
        SuffixStart::AfterRound0 => 0,
        SuffixStart::AfterFirst => 1,
        SuffixStart::AfterOptional => 2,
    };
    let mut slot = SUFFIX_GROUPS[..first_group].iter().sum::<usize>();
    // `base`: the next position counting no optional slot (the inert layout); a slot past the
    // optional group sits at `base + 4` when the optional round is live and the suffix covers
    // it; an optional slot `i` sits at `base + i`.
    let mut base = 0usize;
    let mut acc: Option<Ext> = None;
    for g in first_group..SUFFIX_GROUPS.len() {
        let shifted = g > 1 && first_group <= 1;
        for i in 0..SUFFIX_GROUPS[g] {
            let (low, slope) = slots.prepared[slot];
            let p = if g == 1 {
                powers[base + i]
            } else if shifted && mutation != SuffixMutation::NoShift {
                match slots.opt {
                    Some(o) => b
                        .select(
                            Bit(o.addr()),
                            powers[base].as_cell(),
                            powers[base + 4].as_cell(),
                        )
                        .0
                        .as_ext(),
                    None => powers[base + 4],
                }
            } else if shifted {
                powers[base + 4]
            } else {
                powers[base]
            };
            let p = match slots.first {
                Some(first) if first_group == 0 && g > 1 && mutation != SuffixMutation::NoShift => {
                    b.select(Bit(first.addr()), powers[base - 4].as_cell(), p.as_cell())
                        .0
                        .as_ext()
                }
                _ => p,
            };
            let mut factor = b.emul_add(slope, p, low);
            if let (Some(l), false) = (slots.live[slot], mutation == SuffixMutation::DeadFactors) {
                factor = b
                    .select(Bit(l.addr()), one.as_cell(), factor.as_cell())
                    .0
                    .as_ext();
            }
            acc = Some(match acc {
                None => factor,
                Some(a) => b.emul(a, factor),
            });
            slot += 1;
            if g != 1 {
                base += 1;
            }
        }
    }
    acc.expect("a nonempty suffix")
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod chain_case_tests {
    use super::*;

    /// The production chain config (the BLAKE3 base's, the leaf's own) at a group of `h`.
    fn config(h: usize) -> multilinear::whir_chain::ChainConfig {
        crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)])
    }

    /// ★ D-ROUTE2-OPENINGS piece 1, the shape oracle against the design's table (section 1): at
    /// `h` 21 / 23 / 26 / 27 the schedule, the queried domain logs, depths, siblings, query counts
    /// and the final round equal the design's READ values; round 0 queries 229 at every admitted
    /// height and `t`; the index variables are 0 / 1 / 2 / 2 for `t` 1..4 and change no domain,
    /// depth, cap or count.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_chain_cases_are_the_designs_table() {
        // (h, schedule, queried D, d, d − c, Q, final (r, v)).
        type Row = (
            usize,
            &'static [usize],
            &'static [usize],
            &'static [usize],
            &'static [usize],
            &'static [usize],
            (usize, usize),
        );
        let table: [Row; 4] = [
            (
                21,
                &[6, 4, 4, 4, 3],
                &[22, 19, 16],
                &[16, 15, 12],
                &[8, 9, 6],
                &[229, 57, 46],
                (2, 7),
            ),
            (
                23,
                &[6, 4, 4, 4, 4, 1],
                &[24, 21, 18],
                &[18, 17, 14],
                &[10, 11, 8],
                &[229, 57, 46],
                (2, 9),
            ),
            (
                26,
                &[6, 4, 4, 4, 4, 4],
                &[27, 24, 21, 18],
                &[21, 20, 17, 14],
                &[13, 14, 11, 8],
                &[229, 57, 46, 39],
                (3, 8),
            ),
            (
                27,
                &[6, 4, 4, 4, 4, 4, 1],
                &[28, 25, 22, 19],
                &[22, 21, 18, 15],
                &[14, 15, 12, 9],
                &[229, 57, 46, 39],
                (3, 9),
            ),
        ];
        for (h, schedule, dl, d, sib, q, fin) in table {
            let c = chain_case(&config(h), h, 1);
            println!("CASE h {h}: {c:?}");
            assert_eq!(c.schedule, schedule, "h {h}: schedule");
            let queried: Vec<usize> = c.queried().collect();
            assert_eq!(
                queried.iter().map(|&r| c.domain_log[r]).collect::<Vec<_>>(),
                dl,
                "h {h}: queried domain logs"
            );
            assert_eq!(
                queried.iter().map(|&r| c.depth(r)).collect::<Vec<_>>(),
                d,
                "h {h}: depths"
            );
            assert_eq!(
                queried.iter().map(|&r| c.siblings(r)).collect::<Vec<_>>(),
                sib,
                "h {h}: siblings"
            );
            assert_eq!(
                queried.iter().map(|&r| c.queries[r]).collect::<Vec<_>>(),
                q,
                "h {h}: query counts"
            );
            assert_eq!(c.final_at, Some(fin), "h {h}: final round");
        }
        for h in 21..=27 {
            for t in 1..=4 {
                let c = chain_case(&config(h), h, t);
                assert_eq!(c.queries[0], 229, "h {h} t {t}: round 0's count");
                assert_eq!(
                    c.index_vars,
                    [0, 1, 2, 2][t - 1],
                    "h {h} t {t}: index variables"
                );
                let one = chain_case(&config(h), h, 1);
                assert_eq!(
                    (&c.schedule, &c.domain_log, &c.queries, &c.caps, c.final_at),
                    (
                        &one.schedule,
                        &one.domain_log,
                        &one.queries,
                        &one.caps,
                        one.final_at
                    ),
                    "h {h} t {t}: the index changes no geometry"
                );
            }
        }
    }

    /// The generic height-charged config (not the BLAKE3 base's) queries 228 at round 0 below 23
    /// variables and 229 from 23: a different config, never a witness-selected arm of the pinned
    /// one (design rule (a)).
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_generic_config_charges_228_below_23() {
        let generic = |h: usize| {
            crate::multilinear_prove::chain_config_under(
                &crate::zf_format::ZfFormat::DEFAULT,
                &[(1, h)],
            )
        };
        let q = |h: usize| generic(h).num_queries;
        println!(
            "GENERIC round-0 counts h 21 / 22 / 23 / 27: {} / {} / {} / {}",
            q(21),
            q(22),
            q(23),
            q(27)
        );
        assert_eq!((q(21), q(22), q(23), q(27)), (228, 228, 229, 229));
        for h in [21, 23, 26, 27] {
            assert_eq!(config(h).num_queries, 229, "the pinned format at {h}");
        }
    }

    /// The envelope's named refusals.
    #[test]
    fn the_opening_envelope_by_class() {
        let inside = opening_allowed;
        assert!(
            inside('C', false, 27, 4) && !inside('C', false, 27, 3) && !inside('C', false, 26, 4)
        );
        assert!(inside('K', false, 27, 4) && !inside('K', false, 27, 2));
        assert!(inside('K', true, 27, 1) && inside('K', true, 27, 4) && !inside('K', true, 26, 1));
        assert!(
            inside('F', false, 15, 1) && inside('F', false, 27, 4) && !inside('F', false, 14, 1)
        );
        assert!(
            inside('P', false, 26, 1) && inside('P', false, 27, 1) && !inside('P', false, 25, 1)
        );
        assert!(!inside('P', false, 27, 2) && opening_envelope('X', false).is_none());
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod round0_leaf_tests {
    use super::*;
    use crate::lfm::compiler::{NUM_CHIPS, chip, chip_rows_of, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, word_as_base};
    use math::field::element::FieldElement;

    fn felts(seed: u64, n: usize) -> Vec<u64> {
        (0..n as u64)
            .map(|i| (seed ^ i).wrapping_mul(0x9E37_79B9_7F4A_7C15) % 0xFFFF_FFFF_0000_0001)
            .collect()
    }

    /// The native leaf: singleton `Blake3Std(values)` at t = 1, the joint leaf at t ≥ 2.
    fn native(values: &[u64], t: usize) -> [u8; 32] {
        use crypto::hash::blake3::Blake3Std;
        let live = &values[..t * R0_BLOCK];
        if t == 1 {
            use digest::Update;
            let mut h = Blake3Std::new();
            for v in live {
                h.update(&v.to_be_bytes());
            }
            h.finalize_digest()
        } else {
            let fe: Vec<FieldElement<math::field::goldilocks::GoldilocksField>> =
                live.iter().map(|&v| FieldElement::from(v)).collect();
            crypto::merkle_tree::backends::blake3_joint::joint_leaf(&fe, t).expect("a joint leaf")
        }
    }

    fn program(mutation: LeafMutation) -> (crate::lfm::compiler::LfmProgram, [usize; NUM_CHIPS]) {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(1 + (R0_MAX_POLYS * R0_BLOCK) as u32);
        let t = b.hint_felt(arena, 0);
        let values: Vec<Felt> = (0..R0_MAX_POLYS * R0_BLOCK)
            .map(|i| b.hint_felt(arena, 1 + i as u32))
            .collect();
        let oh = emit_value_onehot(&mut b, t, &[1, 2, 3, 4]);
        let setup = emit_round0_setup(&mut b, &oh, mutation);
        let from = b.instrs().len();
        let (d, effective) = emit_round0_leaf(&mut b, &setup, &values, mutation);
        let mut rows = [0usize; NUM_CHIPS];
        for i in &b.instrs()[from..] {
            let (c, n) = chip_rows_of(i);
            rows[c] += n;
        }
        for &c in d.cells() {
            b.public(c);
        }
        for e in effective {
            b.public(e.as_cell());
        }
        (compile(b.finish()), rows)
    }

    fn run(
        p: &crate::lfm::compiler::LfmProgram,
        t: u64,
        values: &[u64],
    ) -> Result<([u8; 32], Vec<u64>), String> {
        let words = std::iter::once(t)
            .chain(values.iter().copied())
            .map(|v| base_word(FE::from(v)))
            .collect();
        let exec = execute(p, &[words]).map_err(|e| format!("{e:?}"))?;
        let mut d = [0u8; 32];
        for (k, (_, word)) in exec.public_words[..2].iter().enumerate() {
            for (l, lane) in word.iter().enumerate() {
                let v = u32::try_from(lane.canonical()).expect("a lane");
                d[16 * k + 4 * l..16 * k + 4 * l + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let eff = exec.public_words[2..]
            .iter()
            .map(|(_, w)| word_as_base(w).expect("base").canonical())
            .collect();
        Ok((d, eff))
    }

    /// ★ D-ROUTE2-OPENINGS piece 2: one program's round-0 leaf at t = 1..4 (a cell) equals the
    /// native leaf (singleton `Blake3Std` with `CHUNK_START`; joint past the 1,024-byte chunk at
    /// t ≥ 2), with junk in the dead blocks; the effective values are the live ones and zeros. The
    /// last live value changed moves the digest, the first dead one does not; t = 0 and 5 have
    /// no execution. Mutants: one midstate (t = 2, 3), no START (t = 1), interior finals (all),
    /// dead blocks unmasked (the effective dead values move).
    #[test]
    fn a_bounded_round0_leaf_is_the_native_leaf_at_every_t() {
        let (honest, rows) = program(LeafMutation::Honest);
        println!(
            "R0LEAF rows by chip: HINT {} LANES {} B3L {} SELECT {} BALU {} CONST {} (all {:?})",
            rows[chip::HINT],
            rows[chip::LANES],
            rows[chip::B3L],
            rows[chip::SELECT],
            rows[chip::BALU],
            rows[chip::CONST],
            rows
        );
        assert_eq!(rows[chip::B3L], 36, "36 compressions a leaf");
        for t in 1..=4usize {
            let mut values = felts(0xA0 + t as u64, R0_MAX_POLYS * R0_BLOCK);
            for v in &mut values[t * R0_BLOCK..] {
                *v = (*v | 1) % 0xFFFF_FFFF_0000_0001;
            }
            let (d, eff) = run(&honest, t as u64, &values).expect("executes");
            assert_eq!(d, native(&values, t), "t {t}: the native leaf");
            for (i, (&e, &v)) in eff.iter().zip(&values).enumerate() {
                let want = if i < t * R0_BLOCK { v } else { 0 };
                assert_eq!(e, want, "t {t}: effective value {i}");
            }
            let mut last = values.clone();
            last[t * R0_BLOCK - 1] ^= 1;
            assert_ne!(
                run(&honest, t as u64, &last).expect("executes").0,
                d,
                "t {t}: last live"
            );
            if t < R0_MAX_POLYS {
                let mut first = values.clone();
                first[t * R0_BLOCK] ^= 2;
                assert_eq!(
                    run(&honest, t as u64, &first).expect("executes").0,
                    d,
                    "t {t}: dead"
                );
            }
        }
        let values = felts(7, R0_MAX_POLYS * R0_BLOCK);
        assert!(run(&honest, 0, &values).is_err(), "t = 0");
        assert!(run(&honest, 5, &values).is_err(), "t = 5");
        let moved = |m: LeafMutation, ts: &[usize]| {
            let (p, _) = program(m);
            ts.iter().all(|&t| {
                let v = felts(0xB0 + t as u64, R0_MAX_POLYS * R0_BLOCK);
                run(&p, t as u64, &v).map_or(true, |(d, _)| d != native(&v, t))
            })
        };
        assert!(moved(LeafMutation::OneMidstate, &[2, 3]), "OneMidstate");
        assert!(moved(LeafMutation::NoStart, &[1]), "NoStart");
        assert!(
            moved(LeafMutation::InteriorFinal, &[1, 2, 3, 4]),
            "InteriorFinal"
        );
        let (p, _) = program(LeafMutation::DeadUnmasked);
        let v = felts(0xC1, R0_MAX_POLYS * R0_BLOCK);
        let (_, eff) = run(&p, 1, &v).expect("executes");
        assert!(
            eff[R0_BLOCK..].iter().any(|&e| e != 0),
            "DeadUnmasked leaves dead values"
        );
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod index_sumcheck_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, ext_word, word_as_ext};

    fn ext(seed: u64) -> FEE {
        let f = |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
        FEE::new([f(1), f(2), f(3)])
    }

    /// A post-squeeze prefix: one absorbed extension and a draw.
    fn prefix(b: &mut LfmBuilder) -> WhirTranscript {
        let mut t = WhirTranscript::for_builder(b);
        let x = b.ext_const(&ext(0xFEED));
        t.absorb_ext(b, x);
        let _ = t.sample_ext(b);
        t
    }

    /// The program: the bounded sumcheck from the arena (t, 8 message pairs), then each t's
    /// native replay (`6 + i` messages, `emit_eq_index`) from the same prefix; every part publishes
    /// (claim, 6 data challenges, 4 e_p, the next draw).
    fn program(mutation: IndexMutation) -> crate::lfm::compiler::LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(1 + 16);
        let t = b.hint_felt(arena, 0);
        let messages: Vec<Vec<Ext>> = (0..8)
            .map(|j| {
                (0..2)
                    .map(|k| b.hint_word(arena, 1 + 2 * j + k).as_ext())
                    .collect()
            })
            .collect();
        let y = b.ext_const(&ext(0xC1A1));
        let oh = emit_value_onehot(&mut b, t, &[1, 2, 3, 4]);
        let setup = emit_round0_setup(&mut b, &oh, LeafMutation::Honest);
        let mut tr = prefix(&mut b);
        let got = emit_index_sumcheck(&mut b, &mut tr, y, &messages, &setup, mutation);
        let next = tr.sample_ext(&mut b);
        let publish = |b: &mut LfmBuilder, claim: Ext, data: &[Ext], eqs: &[Ext], next: Ext| {
            for x in std::iter::once(&claim)
                .chain(data)
                .chain(eqs)
                .chain([&next])
            {
                b.public(x.as_cell());
            }
        };
        publish(&mut b, got.claim, &got.data, &got.eqs, next);
        let one = b.ext_const(&FEE::one());
        let zero = b.ext_const(&FEE::zero());
        for t in 1..=R0_MAX_POLYS {
            let m = [0, 1, 2, 2][t - 1];
            let mut tr = prefix(&mut b);
            let mut claim = y;
            let mut point = Vec::new();
            for values in &messages[..6 + m] {
                for &v in values {
                    tr.absorb_ext(&mut b, v);
                }
                let c = tr.sample_ext(&mut b);
                claim = crate::lfm::whir_poly::emit_sumcheck_round(&mut b, claim, values, c);
                point.push(c);
            }
            let mut eqs = if t >= 2 {
                crate::lfm::whir_chain::emit_eq_index(&mut b, &point[6..], t, one)
            } else {
                vec![one]
            };
            eqs.resize(R0_MAX_POLYS, zero);
            let next = tr.sample_ext(&mut b);
            publish(&mut b, claim, &point[..6], &eqs, next);
        }
        compile(b.finish())
    }

    fn run(p: &crate::lfm::compiler::LfmProgram, t: u64, msgs: &[FEE]) -> Result<Vec<FEE>, String> {
        let words = std::iter::once(base_word(FE::from(t)))
            .chain(msgs.iter().map(ext_word))
            .collect();
        execute(p, &[words])
            .map(|e| {
                e.public_words
                    .iter()
                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                    .collect()
            })
            .map_err(|e| format!("{e:?}"))
    }

    /// ★ D-ROUTE2-OPENINGS piece 3 (index sumcheck): one program runs round 0's sumcheck with
    /// 6 / 7 / 8 / 8 messages for t = 1..4 (a cell) from a post-squeeze prefix and equals the
    /// native replay's residual, data challenges, `e_p` (t = 3 without a fourth) and next draw. A
    /// nonzero dead index value has no execution; a changed live one moves the residual.
    /// Mutants: a dead message advancing the transcript moves the next draw (t = 1, 2); without
    /// the zero rule junk in a dead message executes; t = 3 keeping its fourth moves `e_3`.
    #[test]
    fn a_counted_index_sumcheck_is_the_native_round0() {
        let honest = program(IndexMutation::Honest);
        let width = 1 + 6 + 4 + 1;
        for t in 1..=4usize {
            let m = [0, 1, 2, 2][t - 1];
            let msgs: Vec<FEE> = (0..16)
                .map(|k| {
                    if k < 2 * (6 + m) {
                        ext(100 * t as u64 + k as u64)
                    } else {
                        FEE::zero()
                    }
                })
                .collect();
            let got = run(&honest, t as u64, &msgs).unwrap_or_else(|e| panic!("t {t}: {e}"));
            let native = &got[width * t..width * (t + 1)];
            assert_eq!(&got[..width], native, "t {t}: the native round 0");
            if m < 2 {
                let mut junk = msgs.clone();
                junk[2 * (6 + m)] = ext(9);
                assert!(
                    run(&honest, t as u64, &junk).is_err(),
                    "t {t}: junk in a dead message"
                );
                let p = program(IndexMutation::NoDeadZero);
                assert!(
                    run(&p, t as u64, &junk).is_ok(),
                    "t {t}: NoDeadZero executes the junk"
                );
                let p = program(IndexMutation::DeadAdvances);
                let g = run(&p, t as u64, &msgs).expect("executes");
                assert_ne!(
                    g[width - 1],
                    native[width - 1],
                    "t {t}: DeadAdvances moves the draw"
                );
            }
            let mut live = msgs.clone();
            live[2 * (6 + m) - 1] += FEE::one();
            let g = run(&honest, t as u64, &live).expect("executes");
            assert_ne!(g[0], got[0], "t {t}: a changed live value");
        }
        let p = program(IndexMutation::ThreeKeepsFourth);
        let msgs: Vec<FEE> = (0..16).map(|k| ext(300 + k as u64)).collect();
        let g = run(&p, 3, &msgs).expect("executes");
        assert_ne!(g[10], FEE::zero(), "ThreeKeepsFourth: e_3 moves off zero");
        assert!(
            run(&honest, 0, &msgs).is_err() && run(&honest, 5, &msgs).is_err(),
            "t out of range"
        );
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod commit_entry_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, ext_word, word_as_ext};

    const LABEL: u64 = 0x4C;
    const H_MAX: usize = 27;

    fn ext(seed: u64) -> FEE {
        let f = |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
        FEE::new([f(1), f(2), f(3)])
    }

    fn config() -> multilinear::whir_chain::ChainConfig {
        crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, 27)])
    }

    /// The program: from the arena (h, t, the root's two words, four answers) the bounded entry
    /// (z₀'s powers to 27, the next draw, γ′ and the answers' share after a γ draw), then for each
    /// case the native entry over its hand-built prefix (`commit_ood_prefix` of a `t`-polynomial
    /// stack of `2^h`), its next draw, and the native answer share `Σ_{p<t} γ′^(p+1)·a_p`.
    fn program(cases: &[(usize, usize)]) -> crate::lfm::compiler::LfmProgram {
        let config = config();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(4 + 4);
        let h = b.hint_felt(arena, 0);
        let t = b.hint_felt(arena, 1);
        let root =
            super::super::edsl::WrapDigest::from_pair(b.hint_word(arena, 2), b.hint_word(arena, 3));
        let answers: Vec<Ext> = (0..4).map(|p| b.hint_word(arena, 4 + p).as_ext()).collect();
        let h_oh = emit_value_onehot(&mut b, h, &(21..=27).collect::<Vec<_>>());
        let t_oh = emit_value_onehot(&mut b, t, &[1, 2, 3, 4]);
        let setup = emit_round0_setup(&mut b, &t_oh, LeafMutation::Honest);
        let (point, mut tr) = emit_commit_ood_entry(
            &mut b,
            CommitLabel::Const(LABEL),
            h,
            &h_oh,
            t,
            config.log_blowup,
            config.fold_word(),
            root,
        );
        let next = tr.sample_ext(&mut b);
        let (g2, share) = emit_answer_share(&mut b, &mut tr, &answers, &setup);
        for x in point.iter().chain([&next, &g2, &share]) {
            b.public(x.as_cell());
        }
        let zero = b.ext_const(&FEE::zero());
        for &(hc, tc) in cases {
            let layout =
                multilinear::stacking::StackedLayout::build(&vec![hc; tc], hc).expect("layout");
            assert_eq!((layout.n_stack(), layout.num_polys()), (hc, tc));
            let prefix =
                stark::multilinear_block::commit_ood_prefix(LABEL as usize, &layout, &config);
            let (mut native, mut ntr) = crate::lfm::whir_block::emit_commit_ood_transcript(
                &mut b,
                &prefix,
                root.cells(),
                hc,
                hc + config.log_blowup,
            );
            native.resize(H_MAX, zero);
            let next = ntr.sample_ext(&mut b);
            let g2 = ntr.sample_ext(&mut b);
            let mut scale = g2;
            let mut share = zero;
            for &a in &answers[..tc] {
                share = b.emul_add(scale, a, share);
                scale = b.emul(scale, g2);
            }
            for x in native.iter().chain([&next, &g2, &share]) {
                b.public(x.as_cell());
            }
        }
        compile(b.finish())
    }

    /// ★ D-ROUTE2-OPENINGS piece 3b: one program's commit OOD entry and answer share at data
    /// (h, t) equal the native entry over the hand-built prefix (label, h, t, blowup, fold word as
    /// little-endian u64s, then the root) at (21, 1), (23, 1), (26, 1), (27, 1..4): the point's
    /// first h powers, the next draw, γ′ and `Σ_{p<t} γ′^(p+1)·a_p` (t = 3: no fourth slot). A
    /// nonzero dead answer has no execution; another (h, t) under the same root is another draw.
    #[test]
    fn a_commit_entry_at_data_shape_is_the_native_prefix() {
        let cases = [
            (21, 1),
            (23, 1),
            (26, 1),
            (27, 1),
            (27, 2),
            (27, 3),
            (27, 4),
        ];
        let p = program(&cases);
        let width = H_MAX + 3;
        let root_words: Vec<u64> = vec![0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10];
        let run = |h: usize, t: usize, answers: &[FEE]| -> Result<Vec<FEE>, String> {
            let lanes = |k: usize| -> crate::lfm::word::LfmWord {
                core::array::from_fn(|l| FE::from(root_words[k] + l as u64))
            };
            let words: Vec<_> = [base_word(FE::from(h as u64)), base_word(FE::from(t as u64))]
                .into_iter()
                .chain([lanes(0), lanes(1)])
                .chain(answers.iter().map(ext_word))
                .collect();
            execute(&p, &[words])
                .map(|e| {
                    e.public_words
                        .iter()
                        .map(|(_, w)| word_as_ext(w).expect("ext"))
                        .collect()
                })
                .map_err(|e| format!("{e:?}"))
        };
        let mut draws = std::collections::BTreeSet::new();
        for (i, &(h, t)) in cases.iter().enumerate() {
            let answers: Vec<FEE> = (0..4)
                .map(|q| {
                    if q < t {
                        ext(50 + q as u64)
                    } else {
                        FEE::zero()
                    }
                })
                .collect();
            let got = run(h, t, &answers).unwrap_or_else(|e| panic!("({h}, {t}): {e}"));
            let native = &got[width * (1 + i)..width * (2 + i)];
            assert_eq!(&got[..h], &native[..h], "({h}, {t}): the point");
            assert_eq!(
                &got[H_MAX..width],
                &native[H_MAX..width],
                "({h}, {t}): draws and share"
            );
            draws.insert(format!("{:?}", got[H_MAX]));
            if t < 4 {
                let mut dead = answers.clone();
                dead[t] = ext(9);
                assert!(
                    run(h, t, &dead).is_err(),
                    "({h}, {t}): a nonzero dead answer"
                );
            }
        }
        assert_eq!(draws.len(), cases.len(), "each (h, t) its own next draw");
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod label_cell_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, word_as_ext};

    /// ★ Route 2 pair (review R-ROUTE2-PAIR-FMT F1 / F7): a commit-time prefix whose label is a
    /// runtime cell draws what the constant prefix of the same label draws, at a variable group's
    /// bounded entry (27, 4) and at a pinned group's plain prefix; another label value is another
    /// draw. Labels of both owners (bit 23) and the top class.
    #[test]
    fn a_label_cell_draws_what_the_constant_label_draws() {
        let config = crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, 27)]);
        let layout = multilinear::stacking::StackedLayout::build(&[27; 4], 27).expect("layout");
        let program = |label: u64| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
                .with_b3_lean(true);
            let arena = b.declare_arena(5);
            let cell = b.hint_felt(arena, 0);
            let h = b.hint_felt(arena, 1);
            let t = b.hint_felt(arena, 2);
            let root = super::super::edsl::WrapDigest::from_pair(
                b.hint_word(arena, 3),
                b.hint_word(arena, 4),
            );
            let h_oh = emit_value_onehot(&mut b, h, &[27]);
            for l in [CommitLabel::Cell(cell), CommitLabel::Const(label)] {
                let (point, mut tr) = emit_commit_ood_entry(
                    &mut b,
                    l,
                    h,
                    &h_oh,
                    t,
                    config.log_blowup,
                    config.fold_word(),
                    root,
                );
                let next = tr.sample_ext(&mut b);
                b.public(point[1].as_cell());
                b.public(next.as_cell());
                let (point, mut tr) = crate::lfm::whir_block::emit_commit_ood_transcript_labelled(
                    &mut b,
                    l,
                    &layout,
                    &config,
                    root.cells(),
                );
                let next = tr.sample_ext(&mut b);
                b.public(point[1].as_cell());
                b.public(next.as_cell());
            }
            compile(b.finish())
        };
        let run = |label: u64, cell: u64| -> Vec<FEE> {
            let lanes = |k: u64| -> crate::lfm::word::LfmWord {
                core::array::from_fn(|l| FE::from(0x0102_0304 * (k + 1) + l as u64))
            };
            let words = vec![
                base_word(FE::from(cell)),
                base_word(FE::from(27u64)),
                base_word(FE::from(4u64)),
                lanes(0),
                lanes(1),
            ];
            execute(&program(label), &[words])
                .expect("executes")
                .public_words
                .iter()
                .map(|(_, w)| word_as_ext(w).expect("ext"))
                .collect()
        };
        for label in [
            0x0300_0000u64,
            0x0380_0002,
            (6 << 24) | 5,
            (5 << 24) | (1 << 23) | 7,
        ] {
            let got = run(label, label);
            assert_eq!(got[..4], got[4..], "label {label:#x}: cell = constant");
            let other = run(label, label ^ (1 << 23));
            assert_ne!(
                other[..4],
                other[4..],
                "label {label:#x}: the owner bit moves the draw"
            );
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod r0_path_tests {
    use super::*;
    use crate::lfm::compiler::{NUM_CHIPS, chip, chip_rows_of, compile};
    use crate::lfm::edsl::WrapDigest;
    use crate::lfm::executor::execute;
    use crate::lfm::merkle_cap::{CAP_MUX_OVERRIDE, CapCells, CapMux};
    use crate::lfm::word::{LfmWord, base_word};

    type Node = [u8; 32];

    fn parent(l: &Node, r: &Node) -> Node {
        use crypto::hash::blake3::Blake3Std;
        use digest::Update;
        let mut h = Blake3Std::new();
        h.update(l);
        h.update(r);
        h.finalize_digest()
    }

    fn node(seed: u64) -> Node {
        core::array::from_fn(|i| {
            (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (i % 8 * 8)) as u8 ^ i as u8
        })
    }

    fn words(n: &Node) -> [LfmWord; 2] {
        core::array::from_fn(|w| {
            core::array::from_fn(|l| {
                let o = 16 * w + 4 * l;
                FE::from(u64::from(u32::from_le_bytes([
                    n[o],
                    n[o + 1],
                    n[o + 2],
                    n[o + 3],
                ])))
            })
        })
    }

    /// A consistent opening at depth `d` and query `q < 2^d`: the leaf, the native siblings (walk
    /// order), the 256 cap nodes (the walked node at `q`'s cap index) and the cap's root.
    fn opening(d: usize, q: u64, seed: u64) -> (Node, Vec<Node>, Vec<Node>, Node) {
        let leaf = node(seed);
        let walk: Vec<usize> = (R0_CAP..d).rev().map(|j| ((q >> j) & 1) as usize).collect();
        let sibs: Vec<Node> = (0..d - R0_CAP).map(|k| node(seed + 1 + k as u64)).collect();
        let mut cur = leaf;
        for (bit, sib) in walk.iter().zip(&sibs) {
            cur = if *bit == 0 {
                parent(&cur, sib)
            } else {
                parent(sib, &cur)
            };
        }
        // The cap index: q[7..0] read low first by the mux, i.e. bit k of the index is q[7 − k].
        let idx = (0..R0_CAP).fold(0usize, |acc, k| {
            acc | ((((q >> (R0_CAP - 1 - k)) & 1) as usize) << k)
        });
        let mut cap: Vec<Node> = (0..1 << R0_CAP)
            .map(|i| node(seed + 100 + i as u64))
            .collect();
        cap[idx] = cur;
        let mut level = cap.clone();
        while level.len() > 1 {
            level = level.chunks(2).map(|p| parent(&p[0], &p[1])).collect();
        }
        (leaf, sibs, cap, level[0])
    }

    /// Arena: leaf (2), 14 slot siblings (28), cap (512), root (2), h, q_raw, q_native.
    fn program(
        native_d: Option<usize>,
        mutation: PathMutation,
        mode: CapMux,
    ) -> (crate::lfm::compiler::LfmProgram, [usize; NUM_CHIPS]) {
        CAP_MUX_OVERRIDE.with(|c| c.set(Some(mode)));
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(2 + 28 + 512 + 2 + 3);
        let mut at = 0u32;
        let mut word = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(arena, at - 1)
        };
        let leaf = WrapDigest::from_pair(word(&mut b), word(&mut b));
        let sibs: Vec<WrapDigest> = (0..R0_PATH_SLOTS)
            .map(|_| WrapDigest::from_pair(word(&mut b), word(&mut b)))
            .collect();
        let cap: Vec<WrapDigest> = (0..1 << R0_CAP)
            .map(|_| WrapDigest::from_pair(word(&mut b), word(&mut b)))
            .collect();
        let root = WrapDigest::from_pair(word(&mut b), word(&mut b));
        let root_lanes: Vec<[Felt; 4]> = root.cells().iter().map(|&c| b.unpack(c)).collect();
        let h = b.hint_felt(arena, at);
        let q_raw = b.hint_felt(arena, at + 1);
        let q_native = b.hint_felt(arena, at + 2);
        let cells = CapCells::authenticate_at(&mut b, &cap, R0_CAP, &root_lanes);
        let mut from = b.instrs().len();
        match native_d {
            None => {
                let oh = emit_value_onehot(&mut b, h, &(21..=27).collect::<Vec<_>>());
                let setup = emit_r0_path_setup(&mut b, &oh, mutation);
                from = b.instrs().len();
                let raw = b.bit_dec(q_raw, R0_MAX_DEPTH);
                emit_r0_path(&mut b, leaf, &raw, &sibs, &setup, &cells, mutation);
            }
            Some(d) => {
                let bits = b.bit_dec(q_native, d);
                let walk: Vec<_> = bits.iter().rev().copied().collect();
                let native_sibs = &sibs[R0_PATH_SLOTS - (d - R0_CAP)..];
                cells.verify_path(&mut b, leaf, &walk, native_sibs);
            }
        }
        let mut rows = [0usize; NUM_CHIPS];
        for i in &b.instrs()[from..] {
            let (c, n) = chip_rows_of(i);
            rows[c] += n;
        }
        CAP_MUX_OVERRIDE.with(|c| c.set(None));
        (compile(b.finish()), rows)
    }

    fn arena(d: usize, q: u64, seed: u64, junk: u64, corrupt_last: bool) -> Vec<LfmWord> {
        let (leaf, sibs, cap, root) = opening(d, q, seed);
        let mut slots: Vec<Node> = vec![node(seed + 999); R0_PATH_SLOTS - sibs.len()];
        slots.extend(sibs);
        if corrupt_last {
            slots[R0_PATH_SLOTS - 1][0] ^= 1;
        }
        let mut out: Vec<LfmWord> = words(&leaf).to_vec();
        for n in slots.iter().chain(&cap).chain([&root]) {
            out.extend(words(n));
        }
        let h = d + 5;
        out.extend([h as u64, q | (junk << d), q].map(|v| base_word(FE::from(v))));
        out
    }

    /// ★ D-ROUTE2-OPENINGS piece 4 (round 0 path): ONE program verifies round 0's native paths at
    /// every depth d = 16..22 (h 21..27: 8..14 siblings) with junk in the raw bits above d, at
    /// both ends of each domain (q = 0, q = 2^d − 1) and inside it; a corrupted last sibling and a
    /// flipped cap bit are refused; the native verifier at each d agrees. Mutants: no identity
    /// steps, low-first bits (each refuses an honest opening somewhere). Prices the opening's rows
    /// against the native emitter under the packed and the indexed cap.
    #[test]
    fn a_bounded_r0_path_verifies_every_depth() {
        let qs = |d: usize| [0u64, (1u64 << d) - 1, 0x2_5A5A_5A5A & ((1u64 << d) - 1)];
        let (honest, rows_packed) = program(None, PathMutation::Honest, CapMux::Packed);
        let (_, rows_indexed) = program(None, PathMutation::Honest, CapMux::Indexed);
        let (honest_ix, _) = program(None, PathMutation::Honest, CapMux::Indexed);
        let total = |r: &[usize; NUM_CHIPS]| r.iter().sum::<usize>() + 7 * r[chip::B3L];
        println!(
            "R0PATH bounded rows a query: packed {:?} (= {} with lean rounds), indexed {:?} (= {})",
            rows_packed,
            total(&rows_packed),
            rows_indexed,
            total(&rows_indexed)
        );
        for d in 16..=22 {
            let (native, nrows) = program(Some(d), PathMutation::Honest, CapMux::Packed);
            let (_, nrows_ix) = program(Some(d), PathMutation::Honest, CapMux::Indexed);
            println!(
                "R0PATH native d {d}: packed {} {:?} indexed {} rows a query (bounded packed {:+}, indexed {:+}; bounded indexed vs native packed {:+})",
                total(&nrows),
                nrows,
                total(&nrows_ix),
                total(&rows_packed) as i64 - total(&nrows) as i64,
                total(&rows_indexed) as i64 - total(&nrows_ix) as i64,
                total(&rows_indexed) as i64 - total(&nrows) as i64
            );
            for (k, q) in qs(d).into_iter().enumerate() {
                let seed = 10 * d as u64 + k as u64;
                let good = arena(d, q, seed, 0x2A, false);
                assert!(
                    execute(&native, &[good.clone()]).is_ok(),
                    "native d {d} q {q}"
                );
                assert!(
                    execute(&honest, &[good.clone()]).is_ok(),
                    "bounded d {d} q {q}"
                );
                assert!(
                    execute(&honest_ix, &[good]).is_ok(),
                    "bounded indexed d {d} q {q}"
                );
                let bad = arena(d, q, seed, 0x2A, true);
                assert!(
                    execute(&honest, &[bad.clone()]).is_err(),
                    "d {d}: corrupt last sibling"
                );
                assert!(
                    execute(&native, &[bad]).is_err(),
                    "native d {d}: corrupt last sibling"
                );
                let flip = arena(d, q ^ 1, seed, 0x2A, false);
                let mut wrong = arena(d, q, seed, 0x2A, false);
                let n = wrong.len();
                wrong[n - 2] = flip[n - 2];
                wrong[n - 1] = flip[n - 1];
                assert!(
                    execute(&honest, &[wrong]).is_err(),
                    "d {d}: a flipped cap bit"
                );
            }
        }
        for m in [PathMutation::NoIdentity, PathMutation::LowFirst] {
            let (p, _) = program(None, m, CapMux::Packed);
            let refused = (16..=22).any(|d| {
                qs(d).into_iter().enumerate().any(|(k, q)| {
                    execute(&p, &[arena(d, q, 10 * d as u64 + k as u64, 0x2A, false)]).is_err()
                })
            });
            assert!(refused, "{m:?} is load-bearing");
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod site_path_tests {
    use super::*;
    use crate::lfm::compiler::{NUM_CHIPS, chip, chip_rows_of, compile};
    use crate::lfm::edsl::WrapDigest;
    use crate::lfm::executor::execute;
    use crate::lfm::merkle_cap::{CAP_MUX_OVERRIDE, CapCells, CapMux};
    use crate::lfm::word::{LfmWord, base_word};

    type Node = [u8; 32];

    fn parent(l: &Node, r: &Node) -> Node {
        use crypto::hash::blake3::Blake3Std;
        use digest::Update;
        let mut h = Blake3Std::new();
        h.update(l);
        h.update(r);
        h.finalize_digest()
    }

    fn node(seed: u64) -> Node {
        core::array::from_fn(|i| {
            (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (i % 8 * 8)) as u8 ^ i as u8
        })
    }

    fn words(n: &Node) -> [LfmWord; 2] {
        core::array::from_fn(|w| {
            core::array::from_fn(|l| {
                let o = 16 * w + 4 * l;
                FE::from(u64::from(u32::from_le_bytes([
                    n[o],
                    n[o + 1],
                    n[o + 2],
                    n[o + 3],
                ])))
            })
        })
    }

    /// The site's query depth at each admitted F height (`None`: inert), from piece 1's oracle,
    /// with its cap asserted to be [`SITE_CAP`].
    fn depths(site: Site) -> Vec<(usize, Option<usize>)> {
        (21..=27)
            .map(|h| {
                let config = crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)]);
                let case = chain_case(&config, h, 1);
                let d = case.site_round(site).map(|r| {
                    assert_eq!(case.caps[r], SITE_CAP, "h {h} {site:?}: cap");
                    assert_eq!(case.siblings(r), case.depth(r) - SITE_CAP);
                    case.depth(r)
                });
                (h, d)
            })
            .collect()
    }

    /// A consistent opening at depth `d`, query `q < 2^d`, low-first walk: the leaf, the native
    /// siblings, the 64 cap nodes (the walked node at `q >> (d − 6)`) and the cap's root.
    fn opening(d: usize, q: u64, seed: u64) -> (Node, Vec<Node>, Vec<Node>, Node) {
        let p = d - SITE_CAP;
        let leaf = node(seed);
        let sibs: Vec<Node> = (0..p).map(|k| node(seed + 1 + k as u64)).collect();
        let mut cur = leaf;
        for (j, sib) in sibs.iter().enumerate() {
            cur = if (q >> j) & 1 == 0 {
                parent(&cur, sib)
            } else {
                parent(sib, &cur)
            };
        }
        let mut cap: Vec<Node> = (0..1 << SITE_CAP)
            .map(|i| node(seed + 100 + i as u64))
            .collect();
        cap[(q >> p) as usize] = cur;
        let mut level = cap.clone();
        while level.len() > 1 {
            level = level.chunks(2).map(|x| parent(&x[0], &x[1])).collect();
        }
        (leaf, sibs, cap, level[0])
    }

    /// Arena: leaf (2), `pmax` slot siblings, cap (128), root (2), h, q_raw, q_native. Returns the
    /// program, its per-query rows (after the per-site setup) and the setup's rows.
    fn program(
        site: Site,
        native_d: Option<usize>,
        mutation: SitePathMutation,
        mode: CapMux,
    ) -> (
        crate::lfm::compiler::LfmProgram,
        [usize; NUM_CHIPS],
        [usize; NUM_CHIPS],
    ) {
        let ds = depths(site);
        let pmax = ds.iter().filter_map(|&(_, d)| d).max().unwrap() - SITE_CAP;
        CAP_MUX_OVERRIDE.with(|c| c.set(Some(mode)));
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena((2 + 2 * pmax + 128 + 2 + 3) as u32);
        let mut at = 0u32;
        let mut word = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(arena, at - 1)
        };
        let leaf = WrapDigest::from_pair(word(&mut b), word(&mut b));
        let sibs: Vec<WrapDigest> = (0..pmax)
            .map(|_| WrapDigest::from_pair(word(&mut b), word(&mut b)))
            .collect();
        let cap: Vec<WrapDigest> = (0..1 << SITE_CAP)
            .map(|_| WrapDigest::from_pair(word(&mut b), word(&mut b)))
            .collect();
        let root = WrapDigest::from_pair(word(&mut b), word(&mut b));
        let root_lanes: Vec<[Felt; 4]> = root.cells().iter().map(|&c| b.unpack(c)).collect();
        let h = b.hint_felt(arena, at);
        let q_raw = b.hint_felt(arena, at + 1);
        let q_native = b.hint_felt(arena, at + 2);
        let cells = CapCells::authenticate_at(&mut b, &cap, SITE_CAP, &root_lanes);
        let mut setup_rows = [0usize; NUM_CHIPS];
        let mut from = b.instrs().len();
        match native_d {
            None => {
                let oh = emit_value_onehot(&mut b, h, &(21..=27).collect::<Vec<_>>());
                let s0 = b.instrs().len();
                let lookup = ds.clone();
                let setup = emit_site_path_setup(
                    &mut b,
                    &oh,
                    |h| lookup.iter().find(|&&(x, _)| x == h).and_then(|&(_, d)| d),
                    SITE_CAP,
                    mutation,
                );
                from = b.instrs().len();
                for i in &b.instrs()[s0..from] {
                    let (c, n) = chip_rows_of(i);
                    setup_rows[c] += n;
                }
                let raw = b.bit_dec(q_raw, pmax + SITE_CAP);
                emit_site_path(&mut b, leaf, &raw, &sibs, &setup, &cells, mutation);
            }
            Some(d) => {
                let bits = b.bit_dec(q_native, d);
                cells.verify_path(&mut b, leaf, &bits, &sibs[..d - SITE_CAP]);
            }
        }
        let mut rows = [0usize; NUM_CHIPS];
        for i in &b.instrs()[from..] {
            let (c, n) = chip_rows_of(i);
            rows[c] += n;
        }
        CAP_MUX_OVERRIDE.with(|c| c.set(None));
        (compile(b.finish()), rows, setup_rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn arena(
        pmax: usize,
        h: usize,
        d: usize,
        q: u64,
        seed: u64,
        junk: u64,
        corrupt_last: bool,
    ) -> Vec<LfmWord> {
        let (leaf, sibs, cap, root) = opening(d, q, seed);
        let mut slots = sibs;
        if corrupt_last {
            let n = slots.len();
            slots[n - 1][0] ^= 1;
        }
        slots.extend((slots.len()..pmax).map(|k| node(seed + 999 + k as u64)));
        let mut out: Vec<LfmWord> = words(&leaf).to_vec();
        for n in slots.iter().chain(&cap).chain([&root]) {
            out.extend(words(n));
        }
        out.extend([h as u64, q | (junk << d), q].map(|v| base_word(FE::from(v))));
        out
    }

    /// ★ D-ROUTE2-OPENINGS piece 4b (successor / final paths): for each site (round 1; the
    /// optional round 2; the final round), ONE program verifies the native path at every
    /// admitted F height's depth (from piece 1's oracle: round 1 d 15..21, optional 15..18 at h
    /// 24..27, final 12..15) with junk above d, at q = 0, 2^d − 1 and inside; a corrupt last
    /// sibling and a flipped cap bit are refused; the native verifier at each d agrees; an inert
    /// optional site with junk accepts. Mutants: the deepest checkpoint, the deepest window, an
    /// ungated inert site (each refuses an honest opening somewhere). Prices a query against the
    /// native emitter under both cap modes.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn a_bounded_site_path_verifies_every_depth() {
        let total = |r: &[usize; NUM_CHIPS]| r.iter().sum::<usize>() + 7 * r[chip::B3L];
        for site in [Site::First, Site::Optional, Site::Final] {
            let ds = depths(site);
            let pmax = ds.iter().filter_map(|&(_, d)| d).max().unwrap() - SITE_CAP;
            let qs = |d: usize| [0u64, (1u64 << d) - 1, 0x2_5A5A_5A5A & ((1u64 << d) - 1)];
            let (packed, rows_p, setup_p) =
                program(site, None, SitePathMutation::Honest, CapMux::Packed);
            let (indexed, rows_i, setup_i) =
                program(site, None, SitePathMutation::Honest, CapMux::Indexed);
            println!(
                "SITEPATH {site:?} depths {ds:?}: bounded a query packed {} indexed {} (setup a \
                 site {} / {})",
                total(&rows_p),
                total(&rows_i),
                total(&setup_p),
                total(&setup_i)
            );
            let mut natives = std::collections::BTreeSet::new();
            for &(h, d) in &ds {
                let Some(d) = d else {
                    // Inert: junk leaf and siblings, any q; the honest program checks nothing.
                    let mut a = arena(pmax, h, 15, 0x1234, 7 * h as u64, 0x2A, false);
                    a[0] = base_word(FE::from(5u64));
                    for p in [&packed, &indexed] {
                        assert!(execute(p, &[a.clone()]).is_ok(), "{site:?} inert at h {h}");
                    }
                    let (ungated, _, _) =
                        program(site, None, SitePathMutation::Ungated, CapMux::Packed);
                    assert!(
                        execute(&ungated, &[a]).is_err(),
                        "{site:?}: Ungated is load-bearing at h {h}"
                    );
                    continue;
                };
                let (native_p, nrows_p, _) =
                    program(site, Some(d), SitePathMutation::Honest, CapMux::Packed);
                let (native_i, nrows_i, _) =
                    program(site, Some(d), SitePathMutation::Honest, CapMux::Indexed);
                if natives.insert(d) {
                    println!(
                        "SITEPATH {site:?} native d {d}: packed {} indexed {} (bounded packed \
                         {:+}, indexed {:+}; bounded indexed vs native packed {:+})",
                        total(&nrows_p),
                        total(&nrows_i),
                        total(&rows_p) as i64 - total(&nrows_p) as i64,
                        total(&rows_i) as i64 - total(&nrows_i) as i64,
                        total(&rows_i) as i64 - total(&nrows_p) as i64
                    );
                }
                for (k, q) in qs(d).into_iter().enumerate() {
                    let seed = 10 * h as u64 + k as u64;
                    let good = arena(pmax, h, d, q, seed, 0x2A, false);
                    for (name, p) in [
                        ("native packed", &native_p),
                        ("native indexed", &native_i),
                        ("bounded packed", &packed),
                        ("bounded indexed", &indexed),
                    ] {
                        assert!(
                            execute(p, &[good.clone()]).is_ok(),
                            "{site:?} {name} h {h} d {d} q {q}"
                        );
                    }
                    let bad = arena(pmax, h, d, q, seed, 0x2A, true);
                    for p in [&native_p, &packed, &indexed] {
                        assert!(
                            execute(p, &[bad.clone()]).is_err(),
                            "{site:?} h {h}: corrupt last sibling"
                        );
                    }
                    // A flipped cap bit: the cap and root of the opening at q ^ 2^(d − 6).
                    let flip = arena(pmax, h, d, q ^ (1 << (d - SITE_CAP)), seed, 0x2A, false);
                    let mut wrong = good.clone();
                    let n = wrong.len();
                    let cap_at = 2 + 2 * pmax;
                    wrong[cap_at..n - 3].copy_from_slice(&flip[cap_at..n - 3]);
                    for p in [&packed, &indexed] {
                        assert!(
                            execute(p, &[wrong.clone()]).is_err(),
                            "{site:?} h {h}: a flipped cap bit"
                        );
                    }
                }
            }
            for m in [
                SitePathMutation::LastCheckpoint,
                SitePathMutation::FixedWindow,
            ] {
                let (p, _, _) = program(site, None, m, CapMux::Indexed);
                let refused = ds.iter().any(|&(h, d)| {
                    d.is_some_and(|d| {
                        qs(d).into_iter().enumerate().any(|(k, q)| {
                            let a = arena(pmax, h, d, q, 10 * h as u64 + k as u64, 0x2A, false);
                            execute(&p, &[a]).is_err()
                        })
                    })
                });
                assert!(refused, "{site:?} {m:?} is load-bearing");
            }
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod site_factor_tests {
    use super::*;
    use crate::lfm::compiler::{NUM_CHIPS, chip, chip_rows_of, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word};
    use crate::tables::types::GoldilocksField;
    use multilinear::whir::Domain;

    /// Round 0 or a later site: at each F height, `Some((d, D, k))` from piece 1's oracle.
    fn cases(site: Option<Site>) -> Vec<(usize, Option<(usize, usize, usize)>)> {
        (21..=27)
            .map(|h| {
                let config = crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)]);
                let case = chain_case(&config, h, 1);
                let r = match site {
                    None => Some(0),
                    Some(s) => case.site_round(s),
                };
                (
                    h,
                    r.map(|r| (case.depth(r), case.domain_log[r], case.schedule[r])),
                )
            })
            .collect()
    }

    /// The native fold point `g_D^(−q)` and shift point `ω_d^q` (ω the domain squared `k` times).
    fn host_points(d: usize, dl: usize, k: usize, q: u64) -> (FE, FE) {
        let dom = Domain::<GoldilocksField>::new(dl).unwrap();
        let mut folded = dom.clone();
        for _ in 0..k {
            folded = folded.squared().unwrap();
        }
        assert_eq!(folded.log_size(), d);
        (
            dom.generator().inv().unwrap().pow(q),
            folded.generator().pow(q),
        )
    }

    /// Arena: h, q_raw, q_native, x, y. Bounded (`native = None`): one program for every height;
    /// native at `(d, D, k)`: `edsl::pow_bits` over the native factors (whir_fold's and
    /// emit_shift_claims'). Both assert the two points equal the hinted ones. Returns the program
    /// and its per-query rows (after the per-site factors) and the factors' rows.
    fn program(
        site: Option<Site>,
        native: Option<(usize, usize, usize)>,
        mutation: FactorMutation,
    ) -> (
        crate::lfm::compiler::LfmProgram,
        [usize; NUM_CHIPS],
        [usize; NUM_CHIPS],
    ) {
        let cs = cases(site);
        let width = cs
            .iter()
            .filter_map(|&(_, c)| c.map(|c| c.0))
            .max()
            .unwrap();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let arena = b.declare_arena(5);
        let h = b.hint_felt(arena, 0);
        let q_raw = b.hint_felt(arena, 1);
        let q_native = b.hint_felt(arena, 2);
        let x_want = b.hint_felt(arena, 3);
        let y_want = b.hint_felt(arena, 4);
        let mut setup_rows = [0usize; NUM_CHIPS];
        let mut from = b.instrs().len();
        let (x, y) = match native {
            None => {
                let oh = emit_value_onehot(&mut b, h, &(21..=27).collect::<Vec<_>>());
                let s0 = b.instrs().len();
                let at = |inverse: bool| {
                    let cs = cs.clone();
                    move |h: usize| {
                        cs.iter().find(|&&(x, _)| x == h).and_then(|&(_, c)| {
                            c.map(|(d, dl, _)| (d, if inverse { dl } else { d }))
                        })
                    }
                };
                let fx = emit_site_factors(&mut b, &oh, at(true), width, true, mutation);
                let fy = emit_site_factors(&mut b, &oh, at(false), width, false, mutation);
                from = b.instrs().len();
                for i in &b.instrs()[s0..from] {
                    let (c, n) = chip_rows_of(i);
                    setup_rows[c] += n;
                }
                let raw = b.bit_dec(q_raw, width);
                (
                    emit_point_at(&mut b, &raw, &fx),
                    emit_point_at(&mut b, &raw, &fy),
                )
            }
            Some((d, dl, k)) => {
                let bits = b.bit_dec(q_native, d);
                let dom = Domain::<GoldilocksField>::new(dl).unwrap();
                let g_inv = dom.generator().inv().unwrap();
                let mut folded = dom.clone();
                for _ in 0..k {
                    folded = folded.squared().unwrap();
                }
                let omega = *folded.generator();
                let fx: Vec<FE> = (0..d).map(|i| g_inv.pow(1u64 << i)).collect();
                let fy: Vec<FE> = (0..d).map(|i| omega.pow(1u64 << i)).collect();
                (
                    crate::lfm::edsl::pow_bits(&mut b, &bits, &fx, FE::one()),
                    crate::lfm::edsl::pow_bits(&mut b, &bits, &fy, FE::one()),
                )
            }
        };
        b.assert_eq(x, x_want);
        b.assert_eq(y, y_want);
        let mut rows = [0usize; NUM_CHIPS];
        for i in &b.instrs()[from..] {
            let (c, n) = chip_rows_of(i);
            rows[c] += n;
        }
        (compile(b.finish()), rows, setup_rows)
    }

    fn arena(h: usize, q: u64, junk: u64, d: usize, x: FE, y: FE) -> Vec<LfmWord> {
        vec![
            base_word(FE::from(h as u64)),
            base_word(FE::from(q | (junk << d))),
            base_word(FE::from(q)),
            base_word(x),
            base_word(y),
        ]
    }

    /// ★ D-ROUTE2-OPENINGS piece 4b (domain factors): at round 0 and each later site, ONE program
    /// computes the fold point `g_D^(−q)` and the shift point `ω_d^q` from the raw candidate's
    /// bits with the factors selected once a site by `h` (one above `d`), equal to the native
    /// factors' points (`pow_bits` at the true `d`) at every admitted F height, at q = 0,
    /// 2^d − 1 and inside, with junk above `d`; a point off by one step is refused by both; an
    /// inert site gives 1. Mutants: no factor one above d, the deepest height's factors (each
    /// refuses an honest query somewhere).
    #[test]
    fn site_points_at_a_data_depth_are_the_native_points() {
        let total = |r: &[usize; NUM_CHIPS]| r.iter().sum::<usize>() + 7 * r[chip::B3L];
        for site in [
            None,
            Some(Site::First),
            Some(Site::Optional),
            Some(Site::Final),
        ] {
            let cs = cases(site);
            let (bounded, rows, setup) = program(site, None, FactorMutation::Honest);
            print!(
                "SITEPOINTS {site:?}: bounded a query {} (two points + bit_dec; factors a site \
                 {}); native:",
                total(&rows),
                total(&setup)
            );
            let qs = |d: usize| [0u64, (1u64 << d) - 1, 0x2_5A5A_5A5A & ((1u64 << d) - 1)];
            for &(h, c) in &cs {
                let Some((d, dl, k)) = c else {
                    let a = arena(h, 0x1234, 0x2A, 15, FE::one(), FE::one());
                    assert!(execute(&bounded, &[a]).is_ok(), "{site:?} inert at h {h}");
                    continue;
                };
                let (native, nrows, _) = program(site, Some((d, dl, k)), FactorMutation::Honest);
                print!(" h {h} d {d} {}", total(&nrows));
                for q in qs(d) {
                    let (x, y) = host_points(d, dl, k, q);
                    let good = arena(h, q, 0x2A, d, x, y);
                    assert!(
                        execute(&native, &[good.clone()]).is_ok(),
                        "{site:?} native h {h} q {q}"
                    );
                    assert!(
                        execute(&bounded, &[good]).is_ok(),
                        "{site:?} bounded h {h} q {q}"
                    );
                    let (x1, y1) = host_points(d, dl, k, (q + 1) % (1 << d));
                    for bad in [arena(h, q, 0x2A, d, x1, y), arena(h, q, 0x2A, d, x, y1)] {
                        assert!(execute(&native, &[bad.clone()]).is_err());
                        assert!(execute(&bounded, &[bad]).is_err(), "{site:?} h {h}");
                    }
                }
            }
            println!();
            for m in [FactorMutation::NoOneAbove, FactorMutation::DeepestOnly] {
                let (p, _, _) = program(site, None, m);
                let refused = cs.iter().any(|&(h, c)| {
                    c.is_some_and(|(d, dl, k)| {
                        qs(d).into_iter().any(|q| {
                            let (x, y) = host_points(d, dl, k, q);
                            execute(&p, &[arena(h, q, 0x2A, d, x, y)]).is_err()
                        })
                    })
                });
                assert!(refused, "{site:?} {m:?} is load-bearing");
            }
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod successor_tests {
    use super::*;
    use crate::lfm::compiler::{LfmProgram, NUM_CHIPS, chip, chip_rows_of, compile};
    use crate::lfm::edsl::WrapDigest;
    use crate::lfm::executor::execute;
    use crate::lfm::merkle_cap::CapCells;
    use crate::lfm::whir_chain::{ChainRoundWires, ChainShape, QueryOpening, RoundNonces};
    use crate::lfm::whir_open::{BlockValues, RootLanes, Siblings, TreeAuth};
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_ext};
    use crate::tables::types::{GoldilocksExtension, GoldilocksField};
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
    use crypto::hash::blake3::Blake3Std;
    use multilinear::whir::Domain;
    use std::collections::BTreeMap;

    pub(super) type Host = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;
    pub(super) type Node = [u8; 32];

    pub(super) fn parent(l: &Node, r: &Node) -> Node {
        use digest::Update;
        let mut h = Blake3Std::new();
        h.update(l);
        h.update(r);
        h.finalize_digest()
    }

    pub(super) fn node(seed: u64) -> Node {
        core::array::from_fn(|i| {
            (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (i % 8 * 8)) as u8 ^ i as u8
        })
    }

    pub(super) fn words(n: &Node) -> [LfmWord; 2] {
        core::array::from_fn(|w| {
            core::array::from_fn(|l| {
                let o = 16 * w + 4 * l;
                FE::from(u64::from(u32::from_le_bytes([
                    n[o],
                    n[o + 1],
                    n[o + 2],
                    n[o + 3],
                ])))
            })
        })
    }

    pub(super) fn node_of(ws: &[LfmWord]) -> Node {
        let mut out = [0u8; 32];
        for (w, word) in ws.iter().enumerate() {
            for (l, lane) in word.iter().enumerate() {
                let v = u32::try_from(lane.canonical()).expect("a lane");
                out[16 * w + 4 * l..16 * w + 4 * l + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub(super) fn ext(seed: u64) -> FEE {
        let f = |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
        FEE::new([f(1), f(2), f(3)])
    }

    pub(super) fn root_of(cap: &[Node]) -> Node {
        let mut level = cap.to_vec();
        while level.len() > 1 {
            level = level.chunks(2).map(|x| parent(&x[0], &x[1])).collect();
        }
        level[0]
    }

    pub(super) fn config(h: usize) -> multilinear::whir_chain::ChainConfig {
        crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)])
    }

    pub(super) fn cases() -> Vec<(usize, ChainCase)> {
        (21..=27)
            .map(|h| (h, chain_case(&config(h), h, 1)))
            .collect()
    }

    /// The site's widest path and its query count.
    pub(super) fn site_widths(site: Site) -> (usize, usize) {
        let cs = cases();
        let live: Vec<(usize, usize)> = cs
            .iter()
            .filter_map(|(_, c)| c.site_round(site).map(|r| (c.depth(r), c.queries[r])))
            .collect();
        (
            live.iter().map(|x| x.0).max().unwrap() - SITE_CAP,
            live[0].1,
        )
    }

    /// Arena layout (both programs): h, 4×2 sumcheck, next root (2), next cap (128), y0, nonce,
    /// current cap (128), current root (2), claim in, Q × 16 block, Q × pmax × 2 siblings.
    struct Cells {
        h: Felt,
        sumcheck: Vec<Vec<Ext>>,
        next_root: WrapDigest,
        next_cap: Vec<WrapDigest>,
        y0: Ext,
        nonce: Felt,
        cur_cap: Vec<WrapDigest>,
        cur_root: WrapDigest,
        claim: Ext,
        blocks: Vec<Vec<Ext>>,
        sibs: Vec<Vec<WrapDigest>>,
    }

    fn arena_len(q: usize, pmax: usize) -> u32 {
        (1 + 8 + 2 + 128 + 1 + 1 + 128 + 2 + 1 + 16 * q + 2 * q * pmax) as u32
    }

    fn hint(b: &mut LfmBuilder, q: usize, pmax: usize) -> Cells {
        let arena = b.declare_arena(arena_len(q, pmax));
        let mut at = 0u32;
        let mut w = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(arena, at - 1)
        };
        let h = Felt(w(b).0);
        let sumcheck = (0..4)
            .map(|_| (0..2).map(|_| w(b).as_ext()).collect())
            .collect();
        let next_root = WrapDigest::from_pair(w(b), w(b));
        let next_cap = (0..64).map(|_| WrapDigest::from_pair(w(b), w(b))).collect();
        let y0 = w(b).as_ext();
        let nonce = Felt(w(b).0);
        let cur_cap = (0..64).map(|_| WrapDigest::from_pair(w(b), w(b))).collect();
        let cur_root = WrapDigest::from_pair(w(b), w(b));
        let claim = w(b).as_ext();
        let blocks = (0..q)
            .map(|_| (0..16).map(|_| w(b).as_ext()).collect())
            .collect();
        let sibs = (0..q)
            .map(|_| {
                (0..pmax)
                    .map(|_| WrapDigest::from_pair(w(b), w(b)))
                    .collect()
            })
            .collect();
        Cells {
            h,
            sumcheck,
            next_root,
            next_cap,
            y0,
            nonce,
            cur_cap,
            cur_root,
            claim,
            blocks,
            sibs,
        }
    }

    pub(super) fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true)
    }

    /// A post-squeeze entry (the body follows a draw): one constant extension and a draw.
    pub(super) fn prefix(b: &mut LfmBuilder) -> WhirTranscript {
        let mut tr = WhirTranscript::for_builder(b);
        let x = b.ext_const(&ext(0xFEED));
        tr.absorb_ext(b, x);
        let _ = tr.sample_ext(b);
        tr
    }

    pub(super) fn rows(b: &LfmBuilder, from: usize) -> usize {
        let mut r = [0usize; NUM_CHIPS];
        for i in &b.instrs()[from..] {
            let (c, n) = chip_rows_of(i);
            r[c] += n;
        }
        r.iter().sum::<usize>() + 7 * r[chip::B3L]
    }

    /// The bounded program (one for every h): publishes alphas, γ_ood, the OOD point (max_vars),
    /// folds, per query (power, point (max_vars)), the claim and the next draw. Returns it and
    /// the body's rows.
    fn bounded(site: Site, mutation: SuccessorMutation) -> (LfmProgram, usize) {
        let (pmax, q) = site_widths(site);
        let mut b = builder();
        let c = hint(&mut b, q, pmax);
        let lanes = RootLanes::unpack(&mut b, c.cur_root);
        let cur = CapCells::authenticate_at(&mut b, &c.cur_cap, SITE_CAP, lanes.words());
        let oh = emit_value_onehot(&mut b, c.h, &(21..=27).collect::<Vec<_>>());
        let setup = emit_successor_setup(&mut b, &oh, &cases(), site, 18, mutation);
        let from = b.instrs().len();
        let mut tr = prefix(&mut b);
        let w = SuccessorWires {
            sumcheck: &c.sumcheck,
            next_root: c.next_root,
            next_cap: &c.next_cap,
            y0: c.y0,
            nonce: c.nonce,
            blocks: &c.blocks,
            siblings: &c.sibs,
        };
        let out = emit_successor_body(&mut b, &mut tr, c.claim, &w, &setup, &cur, mutation);
        let next = tr.sample_ext(&mut b);
        let n = rows(&b, from);
        for x in out
            .alphas
            .iter()
            .chain([&out.ood_gamma])
            .chain(&out.ood_point)
        {
            b.public(x.as_cell());
        }
        for f in &out.folds {
            b.public(f.as_cell());
        }
        for (p, pt) in &out.shift {
            b.public(p.as_cell());
            for y in pt {
                b.public(y.as_cell());
            }
        }
        b.public(out.claim.as_cell());
        b.public(next.as_cell());
        (compile(b.finish()), n)
    }

    /// The native round body at `h` (`emit_chain`'s round under the round form, its own
    /// functions), the same publics with the live lengths.
    fn native(site: Site, h: usize) -> (LfmProgram, usize) {
        let (pmax, q) = site_widths(site);
        let config = config(h);
        let shape = ChainShape::new(&config, h);
        let case = chain_case(&config, h, 1);
        let r = case.site_round(site).expect("live");
        let d = case.depth(r);
        let k = shape.schedule[r];
        assert_eq!((shape.grind.0, shape.grind.1, shape.grind.2), (0, 0, 18));
        let mut b = builder();
        let c = hint(&mut b, q, pmax);
        let lanes = RootLanes::unpack(&mut b, c.cur_root);
        let cur = CapCells::authenticate_at(&mut b, &c.cur_cap, SITE_CAP, lanes.words());
        let from = b.instrs().len();
        let one = b.ext_const(&FEE::one());
        let mut tr = prefix(&mut b);
        let mut claim = c.claim;
        let mut alphas = Vec::new();
        for ev in &c.sumcheck {
            for e in ev {
                tr.absorb_ext(&mut b, *e);
            }
            let ch = tr.sample_ext(&mut b);
            claim = crate::lfm::whir_poly::emit_sumcheck_round(&mut b, claim, ev, ch);
            alphas.push(ch);
        }
        let next_lanes = RootLanes::unpack(&mut b, c.next_root);
        tr.absorb_digest_lanes(&mut b, next_lanes.words());
        let z0 = tr.sample_ext(&mut b);
        let current_domain = Domain::<GoldilocksField>::new(shape.domain_log[r]).unwrap();
        let mut succ = current_domain.clone();
        for _ in 0..shape.shrink(r) {
            succ = succ.squared().unwrap();
        }
        let mut folded = current_domain.clone();
        for _ in 0..k {
            folded = folded.squared().unwrap();
        }
        let bound: usize = shape.schedule[..=r].iter().sum();
        let n = shape.chain_vars() - bound;
        let ood_point = crate::lfm::whir_chain::emit_out_of_domain_point(&mut b, z0, &succ, n, one);
        tr.absorb_ext(&mut b, c.y0);
        let gamma = tr.sample_ext(&mut b);
        claim = b.emul_add(gamma, c.y0, claim);
        crate::lfm::whir_transcript::emit_grind_check(&mut b, &mut tr, 18, c.nonce);
        let _next = CapCells::authenticate(&mut b, &c.next_cap, next_lanes.words());
        let openings: Vec<QueryOpening<'_>> = (0..q)
            .map(|j| QueryOpening {
                values: BlockValues::Ext(&c.blocks[j]),
                siblings: Siblings::Child(&c.sibs[j][..d - SITE_CAP]),
            })
            .collect();
        let round = ChainRoundWires {
            sumcheck: &c.sumcheck,
            next_root: Some(c.next_root),
            ood_value: Some(c.y0),
            nonces: RoundNonces {
                folding: None,
                ood: None,
                query: Some(c.nonce),
            },
            current: &openings,
            next: &[],
            current_cap: &[],
            next_cap: &[],
            final_poly: &[],
        };
        let folds = crate::lfm::whir_chain::emit_claim_queries(
            &mut b,
            &mut tr,
            &round,
            &shape,
            r,
            &current_domain,
            &alphas,
            &[TreeAuth::Cap(cur)],
            &[],
        );
        let mut shift = Vec::new();
        claim = crate::lfm::whir_chain::emit_shift_claims(
            &mut b, &mut tr, &shape, r, &folded, &folds, bound, claim, &mut shift,
        );
        let next = tr.sample_ext(&mut b);
        let rows_n = rows(&b, from);
        for x in alphas.iter().chain([&gamma]).chain(&ood_point) {
            b.public(x.as_cell());
        }
        for (_, f) in &folds {
            b.public(f.as_cell());
        }
        for (p, pt, _) in &shift {
            b.public(p.as_cell());
            for y in pt {
                b.public(y.as_cell());
            }
        }
        b.public(claim.as_cell());
        b.public(next.as_cell());
        (compile(b.finish()), rows_n)
    }

    /// The 16-extension leaves' digests (the native `emit_block_leaf`, executed).
    pub(super) fn leaf_digests(blocks: &[Vec<FEE>]) -> Vec<Node> {
        let mut b = builder();
        let arena = b.declare_arena((16 * blocks.len()) as u32);
        for j in 0..blocks.len() {
            let vals: Vec<Ext> = (0..16)
                .map(|i| b.hint_word(arena, (16 * j + i) as u32).as_ext())
                .collect();
            let d = crate::lfm::whir_open::emit_block_leaf(&mut b, BlockValues::Ext(&vals));
            for cell in d.iter() {
                b.public(*cell);
            }
        }
        let p = compile(b.finish());
        let words: Vec<LfmWord> = blocks.iter().flatten().map(ext_word).collect();
        let out = execute(&p, &[words]).expect("leaves");
        let ws: Vec<LfmWord> = out.public_words.iter().map(|(_, w)| *w).collect();
        ws.chunks(2).map(node_of).collect()
    }

    /// A consistent arena at `h`: the host transcript replays the body's bytes to its grind
    /// seed (nonce: the host's smallest at 18 bits) and its `Q` positions; the current tree is
    /// a sparse tree at depth `d` holding a block a queried position (a repeat reuses it).
    fn fixture(site: Site, h: usize, seed: u64) -> Vec<LfmWord> {
        let (pmax, qn) = site_widths(site);
        let case = chain_case(&config(h), h, 1);
        let r = case.site_round(site).expect("live");
        let d = case.depth(r);
        let p = d - SITE_CAP;
        let mut host = Host::new(&[]);
        host.append_field_element(&ext(0xFEED));
        let _ = host.sample_field_element();
        let sumcheck: Vec<FEE> = (0..8).map(|i| ext(seed + i)).collect();
        for pair in sumcheck.chunks(2) {
            host.append_field_element(&pair[0]);
            host.append_field_element(&pair[1]);
            let _ = host.sample_field_element();
        }
        let next_cap: Vec<Node> = (0..64).map(|i| node(seed + 500 + i)).collect();
        let next_root = root_of(&next_cap);
        host.append_bytes(&next_root);
        let _z0 = host.sample_field_element();
        let y0 = ext(seed + 77);
        host.append_field_element(&y0);
        let _gamma = host.sample_field_element();
        let nonce = crypto::grinding::generate_nonce_smallest::<Blake3Std>(&host.state(), 18)
            .expect("a nonce");
        host.append_bytes(&nonce.to_be_bytes());
        let qs: Vec<u64> = (0..qn).map(|_| host.sample_u64(1 << d)).collect();
        let block =
            |q: u64| -> Vec<FEE> { (0..16).map(|i| ext(seed ^ (q << 8) ^ (i + 1000))).collect() };
        let blocks: Vec<Vec<FEE>> = qs.iter().map(|&q| block(q)).collect();
        let leaves = leaf_digests(&blocks);
        // The sparse tree to the cap level.
        let default =
            |l: usize, i: u64| node(seed ^ ((l as u64 + 1) << 48) ^ i.wrapping_mul(0x9E37));
        let mut levels: Vec<BTreeMap<u64, Node>> =
            vec![qs.iter().copied().zip(leaves.iter().copied()).collect()];
        for l in 0..p {
            let cur = &levels[l];
            let mut next = BTreeMap::new();
            for &i in cur.keys() {
                let par = i >> 1;
                if next.contains_key(&par) {
                    continue;
                }
                let get = |x: u64| cur.get(&x).copied().unwrap_or_else(|| default(l, x));
                next.insert(par, parent(&get(2 * par), &get(2 * par + 1)));
            }
            levels.push(next);
        }
        let get = |l: usize, x: u64| levels[l].get(&x).copied().unwrap_or_else(|| default(l, x));
        let cur_cap: Vec<Node> = (0..64).map(|i| get(p, i)).collect();
        let cur_root = root_of(&cur_cap);
        let mut out: Vec<LfmWord> = vec![base_word(FE::from(h as u64))];
        out.extend(sumcheck.iter().map(ext_word));
        out.extend(words(&next_root));
        for n in &next_cap {
            out.extend(words(n));
        }
        out.push(ext_word(&y0));
        out.push(base_word(FE::from(nonce)));
        for n in &cur_cap {
            out.extend(words(n));
        }
        out.extend(words(&cur_root));
        out.push(ext_word(&ext(seed + 99)));
        for blk in &blocks {
            out.extend(blk.iter().map(ext_word));
        }
        for &q in &qs {
            for l in 0..pmax {
                let n = if l < p {
                    get(l, (q >> l) ^ 1)
                } else {
                    node(seed + 7000 + l as u64)
                };
                out.extend(words(&n));
            }
        }
        assert_eq!(out.len() as u32, arena_len(qn, pmax));
        out
    }

    pub(super) fn publics(p: &LfmProgram, a: &[LfmWord]) -> Result<Vec<FEE>, String> {
        execute(p, &[a.to_vec()])
            .map(|e| {
                e.public_words
                    .iter()
                    .map(|(_, w)| word_as_ext(w).expect("ext"))
                    .collect()
            })
            .map_err(|e| format!("{e:?}"))
    }

    /// The bounded publics cut to the live widths `n` (the native layout).
    fn live(v: &[FEE], q: usize, max: usize, n: usize) -> Vec<FEE> {
        let mut out = v[..5 + n].to_vec();
        let mut at = 5 + max;
        out.extend_from_slice(&v[at..at + q]);
        at += q;
        for _ in 0..q {
            out.extend_from_slice(&v[at..at + 1 + n]);
            at += 1 + max;
        }
        out.extend_from_slice(&v[at..at + 2]);
        assert_eq!(at + 2, v.len());
        out
    }

    /// ★ D-ROUTE2-OPENINGS piece 5 (shared successor body, live sites): ONE program per site
    /// (round 1 at h 21..27; the optional round 2 at its live h 24..27) runs the successor round
    /// at a data h and equals the native round body (emit_chain's own functions at the true h) on
    /// a host-replayed transcript: sumcheck challenges, γ_ood, the OOD point, every query's fold,
    /// every shift power and point, the claim and the next draw. A changed block value and a
    /// changed nonce are refused by both. Mutant ShiftNoPowers moves the claim.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn a_successor_round_at_a_data_height_is_the_native_round() {
        use crate::lfm::merkle_cap::{CAP_MUX_OVERRIDE, CapMux};
        for (site, mode) in [Site::First, Site::Optional]
            .into_iter()
            .flat_map(|s| [(s, CapMux::Packed), (s, CapMux::Indexed)])
        {
            CAP_MUX_OVERRIDE.with(|c| c.set(Some(mode)));
            let (pmax, q) = site_widths(site);
            let (prog, brows) = bounded(site, SuccessorMutation::Honest);
            let (noshift, _) = bounded(site, SuccessorMutation::ShiftNoPowers);
            let setup_max = cases()
                .iter()
                .filter_map(|(_, c)| {
                    c.site_round(site)
                        .map(|r| c.schedule[r + 1..].iter().sum::<usize>())
                })
                .max()
                .unwrap();
            print!("SUCCESSOR {site:?} {mode:?} Q {q} pmax {pmax}: bounded body {brows} rows;");
            let mut moved = false;
            for (h, c) in cases() {
                let Some(r) = c.site_round(site) else {
                    continue;
                };
                let n: usize = c.schedule[r + 1..].iter().sum();
                let (nat, nrows) = native(site, h);
                print!(" h {h} native {nrows} ({:+})", brows as i64 - nrows as i64);
                let a = fixture(site, h, 31 * h as u64);
                let want = publics(&nat, &a).unwrap_or_else(|e| panic!("native h {h}: {e}"));
                let got = publics(&prog, &a).unwrap_or_else(|e| panic!("bounded h {h}: {e}"));
                assert_eq!(live(&got, q, setup_max, n), want, "{site:?} h {h}");
                // A changed live block value: the path breaks in both.
                let mut bad = a.clone();
                let at = 1 + 8 + 2 + 128 + 2 + 128 + 2 + 1 + 16 * (q - 1) + 3;
                bad[at][0] += FE::one();
                assert!(publics(&nat, &bad).is_err() && publics(&prog, &bad).is_err());
                // A changed nonce: the work check (or, by chance, nothing else) refuses.
                let mut bad = a.clone();
                bad[1 + 8 + 2 + 128 + 1][0] += FE::one();
                assert!(publics(&prog, &bad).is_err(), "{site:?} h {h}: nonce");
                if let Ok(x) = publics(&noshift, &a) {
                    moved |= x != got;
                } else {
                    moved = true;
                }
            }
            println!();
            assert!(moved, "{site:?}: ShiftNoPowers is load-bearing");
            CAP_MUX_OVERRIDE.with(|c| c.set(None));
        }
    }

    /// The OOD exclusion at a data successor domain: a `z₀` inside the successor's subgroup is
    /// refused at every live h of each site, one just outside accepted; mutant FoldedExclusion
    /// (the folded domain's log) accepts the inside one somewhere.
    #[test]
    fn the_ood_exclusion_follows_the_successor_domain() {
        for site in [Site::First, Site::Optional] {
            let program = |m: SuccessorMutation| {
                let mut b = builder();
                let arena = b.declare_arena(2);
                let h = b.hint_felt(arena, 0);
                let z0 = b.hint_word(arena, 1).as_ext();
                let oh = emit_value_onehot(&mut b, h, &(21..=27).collect::<Vec<_>>());
                let setup = emit_successor_setup(&mut b, &oh, &cases(), site, 18, m);
                let one = b.ext_const(&FEE::one());
                let mut powers = vec![z0];
                for j in 0..setup.max_succ {
                    let s = b.emul(powers[j], powers[j]);
                    powers.push(s);
                }
                emit_ood_exclusion(&mut b, &powers, &setup.exclusion, one);
                compile(b.finish())
            };
            let honest = program(SuccessorMutation::Honest);
            let folded = program(SuccessorMutation::FoldedExclusion);
            let mut caught = false;
            for (h, c) in cases() {
                let Some(r) = c.site_round(site) else {
                    continue;
                };
                let ds = c.domain_log[r + 1];
                let root = |log: usize| {
                    FEE::new([
                        *Domain::<GoldilocksField>::new(log).unwrap().generator(),
                        FE::zero(),
                        FE::zero(),
                    ])
                };
                let run = |p: &LfmProgram, z: FEE| {
                    execute(p, &[vec![base_word(FE::from(h as u64)), ext_word(&z)]]).is_ok()
                };
                assert!(!run(&honest, root(ds)), "{site:?} h {h}: inside refused");
                assert!(
                    run(&honest, root(ds + 1)),
                    "{site:?} h {h}: outside accepted"
                );
                caught |= run(&folded, root(ds));
            }
            assert!(caught, "{site:?}: FoldedExclusion is load-bearing");
        }
    }

    /// The inert-capable program: a post-squeeze entry, the optional body at a hinted h, then an
    /// absorb and a draw; publishes the claim in and out, the OOD weight, every shift weight, the
    /// next draw, and the same entry's next draw with no body.
    fn inert_program(mutation: SuccessorMutation) -> LfmProgram {
        let (pmax, q) = site_widths(Site::Optional);
        let mut b = builder();
        let c = hint(&mut b, q, pmax);
        let lanes = RootLanes::unpack(&mut b, c.cur_root);
        let cur = CapCells::authenticate_at(&mut b, &c.cur_cap, SITE_CAP, lanes.words());
        let oh = emit_value_onehot(&mut b, c.h, &(21..=27).collect::<Vec<_>>());
        let setup = emit_successor_setup(&mut b, &oh, &cases(), Site::Optional, 18, mutation);
        let mut tr = prefix(&mut b);
        let w = SuccessorWires {
            sumcheck: &c.sumcheck,
            next_root: c.next_root,
            next_cap: &c.next_cap,
            y0: c.y0,
            nonce: c.nonce,
            blocks: &c.blocks,
            siblings: &c.sibs,
        };
        let out = emit_successor_body(&mut b, &mut tr, c.claim, &w, &setup, &cur, mutation);
        let after = b.ext_const(&ext(0xAF7E));
        tr.absorb_ext(&mut b, after);
        let next = tr.sample_ext(&mut b);
        let mut reference = prefix(&mut b);
        reference.absorb_ext(&mut b, after);
        let want = reference.sample_ext(&mut b);
        for x in [c.claim, out.claim, out.ood_gamma] {
            b.public(x.as_cell());
        }
        for (p, _) in &out.shift {
            b.public(p.as_cell());
        }
        b.public(next.as_cell());
        b.public(want.as_cell());
        compile(b.finish())
    }

    /// The optional site's arena at an inert h: every wire zero (the packer's), or junk.
    fn inert_arena(h: usize, junk: bool) -> Vec<LfmWord> {
        let (pmax, q) = site_widths(Site::Optional);
        let mut a: Vec<LfmWord> = (0..arena_len(q, pmax) as u64)
            .map(|i| {
                if junk {
                    words(&node(i + 31))[0]
                } else {
                    base_word(FE::zero())
                }
            })
            .collect();
        a[0] = base_word(FE::from(h as u64));
        // The current tree is the live one opened before: a consistent cap and root.
        let cap: Vec<Node> = (0..64).map(|i| node(900 + i)).collect();
        let at = 1 + 8 + 2 + 128 + 1 + 1;
        for (i, n) in cap.iter().enumerate() {
            a[at + 2 * i..at + 2 * i + 2].copy_from_slice(&words(n));
        }
        a[at + 128..at + 130].copy_from_slice(&words(&root_of(&cap)));
        a[at + 130] = ext_word(&ext(5));
        a
    }

    /// ★ D-ROUTE2-OPENINGS piece 5 (the optional body inert, h 21..23): with the packer's zero
    /// wires the body executes, the claim is the incoming one, the OOD and every shift weight are
    /// zero and the next draw is the one with no body; junk in every dead wire changes nothing
    /// (normalized to zero before use). Live heights stay native (the test above). Mutants:
    /// ungated grind, ungated successor-cap check (inert refused), unconditional state (the draw
    /// or the claim moves), the body's draws not marked live (a weight nonzero).
    ///
    /// Production only: the body's shape is route 2's envelope ([`SITE_CAP`]: caps of 2^6 nodes),
    /// the production chain's; `test-security`'s chain has other caps and no such round.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "route 2's envelope is the production chain's; run by the production-posture list"
    )]
    fn an_inert_optional_round_changes_nothing() {
        let honest = inert_program(SuccessorMutation::Honest);
        let run = |p: &LfmProgram, a: &[LfmWord]| publics(p, a);
        for h in 21..=23 {
            let zero =
                run(&honest, &inert_arena(h, false)).unwrap_or_else(|e| panic!("h {h}: {e}"));
            let n = zero.len();
            assert_eq!(zero[1], zero[0], "h {h}: the residual is the entry's");
            assert!(
                zero[2..n - 2].iter().all(|x| *x == FEE::zero()),
                "h {h}: weights zero"
            );
            assert_eq!(
                zero[n - 2],
                zero[n - 1],
                "h {h}: the transcript is the entry's"
            );
            let junk = run(&honest, &inert_arena(h, true)).unwrap_or_else(|e| panic!("h {h}: {e}"));
            assert_eq!(junk[1..], zero[1..], "h {h}: dead wires are normalized");
        }
        let a = inert_arena(22, false);
        for m in [
            SuccessorMutation::UngatedGrind,
            SuccessorMutation::UngatedCap,
        ] {
            assert!(run(&inert_program(m), &a).is_err(), "{m:?} is load-bearing");
        }
        let moved = run(&inert_program(SuccessorMutation::Unconditional), &a).unwrap();
        let n = moved.len();
        assert!(
            moved[1] != moved[0] || moved[n - 2] != moved[n - 1],
            "Unconditional"
        );
        let bypass = run(&inert_program(SuccessorMutation::SamplerAlwaysLive), &a).unwrap();
        assert!(
            bypass[2] != FEE::zero(),
            "SamplerAlwaysLive is load-bearing"
        );
    }

    /// The live / inactive sampler: forced candidates (a miss is `hi = 2^32 − 1, lo ≥ 1`). One
    /// miss takes the second candidate either way; two misses are refused live (and with no
    /// liveness cell, today's emission) and give zero inactive; an inactive canonical draw gives
    /// zero too (dead).
    #[test]
    fn an_inactive_two_miss_is_not_a_refusal() {
        use crate::lfm::transcript_replay::{Candidate, felt_of_candidates_live};
        let program = |live: bool| {
            let mut b = builder();
            let arena = b.declare_arena(5);
            let c: Vec<Candidate> = (0..2)
                .map(|j| Candidate {
                    lo: b.hint_felt(arena, 2 * j),
                    hi: b.hint_felt(arena, 2 * j + 1),
                })
                .collect();
            let l = b.hint_felt(arena, 4);
            let v = felt_of_candidates_live(&mut b, &c, live.then_some(l));
            b.public(v.as_cell());
            compile(b.finish())
        };
        let gated = program(true);
        let plain = program(false);
        let run = |p: &LfmProgram, c: [u64; 4], live: u64| {
            execute(
                p,
                &[c.iter()
                    .chain([&live])
                    .map(|&x| base_word(FE::from(x)))
                    .collect()],
            )
            .map(|e| e.public_words[0].1[0])
        };
        let miss = [7u64, 0xFFFF_FFFF];
        let good = [9u64, 3];
        let two = |a: [u64; 2], b: [u64; 2]| [a[0], a[1], b[0], b[1]];
        let v = FE::from(9 + (3u64 << 32));
        assert_eq!(run(&gated, two(miss, good), 1).unwrap(), v);
        assert_eq!(run(&plain, two(miss, good), 1).unwrap(), v);
        assert_eq!(run(&gated, two(good, miss), 1).unwrap(), v);
        assert!(
            run(&gated, two(miss, miss), 1).is_err(),
            "live two-miss refused"
        );
        assert!(
            run(&plain, two(miss, miss), 0).is_err(),
            "no liveness cell: refused"
        );
        assert_eq!(run(&gated, two(miss, miss), 0).unwrap(), FE::zero());
        assert_eq!(run(&gated, two(good, miss), 0).unwrap(), FE::zero());
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod round0_body_tests {
    use super::successor_tests::{
        Host, Node, builder, cases, config, ext, node, parent, prefix, publics, root_of, rows,
        words,
    };
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::edsl::WrapDigest;
    use crate::lfm::merkle_cap::CapCells;
    use crate::lfm::whir_chain::{ChainRoundWires, ChainShape, QueryOpening, RoundNonces};
    use crate::lfm::whir_open::{BlockValues, RootLanes, Siblings, TreeAuth};
    use crate::lfm::word::{LfmWord, base_word, ext_word};
    use crate::tables::types::GoldilocksField;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::hash::blake3::Blake3Std;
    use math::field::element::FieldElement;
    use multilinear::whir::Domain;
    use std::collections::BTreeMap;

    const VALS: usize = R0_MAX_POLYS * R0_BLOCK;

    fn q0() -> usize {
        cases()[0].1.queries[0]
    }

    /// Arena: h, t, claim, 6 data challenges, 4 `e_p`, next root (2), next cap (128), y0, nonce,
    /// round 0's cap (512), its root (2), Q × 256 values, Q × 14 × 2 sibling words.
    fn arena_len(q: usize) -> usize {
        2 + 1 + 6 + 4 + 2 + 128 + 1 + 1 + 512 + 2 + q * VALS + q * 2 * R0_PATH_SLOTS
    }

    struct Cells {
        h: Felt,
        t: Felt,
        claim: Ext,
        data: Vec<Ext>,
        eqs: [Ext; R0_MAX_POLYS],
        next_root: WrapDigest,
        next_cap: Vec<WrapDigest>,
        y0: Ext,
        nonce: Felt,
        cur_cap: Vec<WrapDigest>,
        cur_root: WrapDigest,
        values: Vec<Vec<Felt>>,
        sibs: Vec<Vec<WrapDigest>>,
    }

    fn hint(b: &mut LfmBuilder, q: usize) -> Cells {
        let arena = b.declare_arena(arena_len(q) as u32);
        let mut at = 0u32;
        let mut w = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(arena, at - 1)
        };
        let h = Felt(w(b).0);
        let t = Felt(w(b).0);
        let claim = w(b).as_ext();
        let data = (0..6).map(|_| w(b).as_ext()).collect();
        let eqs = core::array::from_fn(|_| w(b).as_ext());
        let next_root = WrapDigest::from_pair(w(b), w(b));
        let next_cap = (0..64).map(|_| WrapDigest::from_pair(w(b), w(b))).collect();
        let y0 = w(b).as_ext();
        let nonce = Felt(w(b).0);
        let cur_cap = (0..256)
            .map(|_| WrapDigest::from_pair(w(b), w(b)))
            .collect();
        let cur_root = WrapDigest::from_pair(w(b), w(b));
        let values = (0..q)
            .map(|_| (0..VALS).map(|_| Felt(w(b).0)).collect())
            .collect();
        let sibs = (0..q)
            .map(|_| {
                (0..R0_PATH_SLOTS)
                    .map(|_| WrapDigest::from_pair(w(b), w(b)))
                    .collect()
            })
            .collect();
        Cells {
            h,
            t,
            claim,
            data,
            eqs,
            next_root,
            next_cap,
            y0,
            nonce,
            cur_cap,
            cur_root,
            values,
            sibs,
        }
    }

    fn publish(
        b: &mut LfmBuilder,
        ood_gamma: Ext,
        ood: &[Ext],
        folds: &[Ext],
        shift: &[(Ext, Vec<Felt>)],
        claim: Ext,
        next: Ext,
    ) {
        b.public(ood_gamma.as_cell());
        for x in ood {
            b.public(x.as_cell());
        }
        for f in folds {
            b.public(f.as_cell());
        }
        for (p, pt) in shift {
            b.public(p.as_cell());
            for y in pt {
                b.public(y.as_cell());
            }
        }
        b.public(claim.as_cell());
        b.public(next.as_cell());
    }

    /// The bounded program (one for every `(h, t)`) and its body's rows.
    fn bounded(mutation: Round0Mutation) -> (LfmProgram, usize) {
        let q = q0();
        let mut b = builder();
        let c = hint(&mut b, q);
        let lanes = RootLanes::unpack(&mut b, c.cur_root);
        let cur = CapCells::authenticate_at(&mut b, &c.cur_cap, R0_CAP, lanes.words());
        let hoh = emit_value_onehot(&mut b, c.h, &(21..=27).collect::<Vec<_>>());
        let toh = emit_value_onehot(&mut b, c.t, &[1, 2, 3, 4]);
        let leaf = emit_round0_setup(&mut b, &toh, LeafMutation::Honest);
        let setup = emit_round0_body_setup(&mut b, &hoh, &cases(), 18);
        let from = b.instrs().len();
        let mut tr = prefix(&mut b);
        let w = Round0Wires {
            next_root: c.next_root,
            next_cap: &c.next_cap,
            y0: c.y0,
            nonce: c.nonce,
            values: &c.values,
            siblings: &c.sibs,
        };
        let out = emit_round0_body(
            &mut b, &mut tr, c.claim, &c.data, &c.eqs, &w, &leaf, &setup, &cur, mutation,
        );
        let next = tr.sample_ext(&mut b);
        let n = rows(&b, from);
        publish(
            &mut b,
            out.ood_gamma,
            &out.ood_point,
            &out.folds,
            &out.shift,
            out.claim,
            next,
        );
        (compile(b.finish()), n)
    }

    /// The native round 0 after its sumcheck at `(h, t)`: `emit_chain`'s own functions under the
    /// round form (`emit_claim_queries` with the joint leaf's `eqs`, `emit_shift_claims`).
    fn native(h: usize, t: usize) -> (LfmProgram, usize, usize) {
        let q = q0();
        let config = config(h);
        let base = ChainShape::new(&config, h);
        let shape = if t > 1 { base.run(t) } else { base };
        assert_eq!((shape.grind.0, shape.grind.1, shape.grind.2), (0, 0, 18));
        let d = shape.current_depth(0);
        let k = shape.schedule[0];
        let mut b = builder();
        let c = hint(&mut b, q);
        let lanes = RootLanes::unpack(&mut b, c.cur_root);
        let cur = CapCells::authenticate_at(&mut b, &c.cur_cap, R0_CAP, lanes.words());
        let from = b.instrs().len();
        let one = b.ext_const(&FEE::one());
        let mut tr = prefix(&mut b);
        let mut claim = c.claim;
        let next_lanes = RootLanes::unpack(&mut b, c.next_root);
        tr.absorb_digest_lanes(&mut b, next_lanes.words());
        let z0 = tr.sample_ext(&mut b);
        let current_domain = Domain::<GoldilocksField>::new(shape.domain_log[0]).unwrap();
        let mut succ = current_domain.clone();
        for _ in 0..shape.shrink(0) {
            succ = succ.squared().unwrap();
        }
        let mut folded = current_domain.clone();
        for _ in 0..k {
            folded = folded.squared().unwrap();
        }
        let bound = shape.messages(0);
        let n = shape.chain_vars() - bound;
        let ood_point = crate::lfm::whir_chain::emit_out_of_domain_point(&mut b, z0, &succ, n, one);
        tr.absorb_ext(&mut b, c.y0);
        let gamma = tr.sample_ext(&mut b);
        claim = b.emul_add(gamma, c.y0, claim);
        crate::lfm::whir_transcript::emit_grind_check(&mut b, &mut tr, 18, c.nonce);
        let _next = CapCells::authenticate(&mut b, &c.next_cap, next_lanes.words());
        let openings: Vec<QueryOpening<'_>> = (0..q)
            .map(|j| QueryOpening {
                values: BlockValues::Base(&c.values[j][..t * R0_BLOCK]),
                siblings: Siblings::Child(&c.sibs[j][R0_PATH_SLOTS - (d - R0_CAP)..]),
            })
            .collect();
        let round = ChainRoundWires {
            sumcheck: &[],
            next_root: Some(c.next_root),
            ood_value: Some(c.y0),
            nonces: RoundNonces {
                folding: None,
                ood: None,
                query: Some(c.nonce),
            },
            current: &openings,
            next: &[],
            current_cap: &[],
            next_cap: &[],
            final_poly: &[],
        };
        let eqs: &[Ext] = if t > 1 { &c.eqs[..t] } else { &[] };
        let folds = crate::lfm::whir_chain::emit_claim_queries(
            &mut b,
            &mut tr,
            &round,
            &shape,
            0,
            &current_domain,
            &c.data,
            &[TreeAuth::Cap(cur)],
            eqs,
        );
        let mut shift = Vec::new();
        claim = crate::lfm::whir_chain::emit_shift_claims(
            &mut b, &mut tr, &shape, 0, &folded, &folds, bound, claim, &mut shift,
        );
        let next = tr.sample_ext(&mut b);
        let nrows = rows(&b, from);
        let fold_values: Vec<Ext> = folds.iter().map(|(_, f)| *f).collect();
        let shift: Vec<(Ext, Vec<Felt>)> = shift.into_iter().map(|(p, pt, _)| (p, pt)).collect();
        publish(&mut b, gamma, &ood_point, &fold_values, &shift, claim, next);
        (compile(b.finish()), nrows, n)
    }

    fn felt(seed: u64) -> u64 {
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17) % 0xFFFF_FFFF_0000_0001
    }

    fn leaf(values: &[u64], t: usize) -> Node {
        let live = &values[..t * R0_BLOCK];
        if t == 1 {
            use digest::Update;
            let mut h = Blake3Std::new();
            for v in live {
                h.update(&v.to_be_bytes());
            }
            h.finalize_digest()
        } else {
            let fe: Vec<FieldElement<math::field::goldilocks::GoldilocksField>> =
                live.iter().map(|&v| FieldElement::from(v)).collect();
            crypto::merkle_tree::backends::blake3_joint::joint_leaf(&fe, t).expect("a joint leaf")
        }
    }

    /// A consistent arena at `(h, t)`: the host transcript replays the body's bytes to the
    /// grind seed (the host's smallest 18-bit nonce) and the `Q₀` positions; round 0's tree is a
    /// sparse tree at depth `d₀` whose leaf at tree index `bitrev(q)` is the native leaf of the
    /// query's values (a repeat reuses it); dead values (blocks `p ≥ t`) are junk.
    fn fixture(h: usize, t: usize, seed: u64) -> Vec<LfmWord> {
        let q = q0();
        let case = chain_case(&config(h), h, 1);
        let d = case.depth(0);
        let p = d - R0_CAP;
        let mut host = Host::new(&[]);
        host.append_field_element(&ext(0xFEED));
        let _ = host.sample_field_element();
        let next_cap: Vec<Node> = (0..64).map(|i| node(seed + 500 + i)).collect();
        let next_root = root_of(&next_cap);
        host.append_bytes(&next_root);
        let _z0 = host.sample_field_element();
        let y0 = ext(seed + 77);
        host.append_field_element(&y0);
        let _gamma = host.sample_field_element();
        let nonce = crypto::grinding::generate_nonce_smallest::<Blake3Std>(&host.state(), 18)
            .expect("a nonce");
        host.append_bytes(&nonce.to_be_bytes());
        let qs: Vec<u64> = (0..q).map(|_| host.sample_u64(1 << d)).collect();
        let values = |x: u64| -> Vec<u64> {
            (0..VALS as u64)
                .map(|i| felt(seed ^ (x << 12) ^ i))
                .collect()
        };
        let rev =
            |x: u64| -> u64 { (0..d).fold(0, |acc, j| acc | (((x >> j) & 1) << (d - 1 - j))) };
        let default =
            |l: usize, i: u64| node(seed ^ ((l as u64 + 1) << 48) ^ i.wrapping_mul(0x9E37));
        let mut levels: Vec<BTreeMap<u64, Node>> =
            vec![qs.iter().map(|&x| (rev(x), leaf(&values(x), t))).collect()];
        for l in 0..p {
            let cur = &levels[l];
            let mut next = BTreeMap::new();
            for &i in cur.keys() {
                let par = i >> 1;
                if next.contains_key(&par) {
                    continue;
                }
                let get = |x: u64| cur.get(&x).copied().unwrap_or_else(|| default(l, x));
                next.insert(par, parent(&get(2 * par), &get(2 * par + 1)));
            }
            levels.push(next);
        }
        let get = |l: usize, x: u64| levels[l].get(&x).copied().unwrap_or_else(|| default(l, x));
        let cur_cap: Vec<Node> = (0..1u64 << R0_CAP).map(|i| get(p, i)).collect();
        let cur_root = root_of(&cur_cap);
        let mut out: Vec<LfmWord> = vec![
            base_word(FE::from(h as u64)),
            base_word(FE::from(t as u64)),
            ext_word(&ext(seed + 99)),
        ];
        out.extend((0..6).map(|i| ext_word(&ext(seed + 200 + i))));
        for pp in 0..R0_MAX_POLYS {
            let e = match (t, pp) {
                (1, 0) => FEE::one(),
                (_, x) if x < t => ext(seed + 300 + x as u64),
                _ => FEE::zero(),
            };
            out.push(ext_word(&e));
        }
        out.extend(words(&next_root));
        for n in &next_cap {
            out.extend(words(n));
        }
        out.push(ext_word(&y0));
        out.push(base_word(FE::from(nonce)));
        for n in &cur_cap {
            out.extend(words(n));
        }
        out.extend(words(&cur_root));
        for &x in &qs {
            out.extend(values(x).into_iter().map(|v| base_word(FE::from(v))));
        }
        for &x in &qs {
            let ti = rev(x);
            for s in 0..R0_PATH_SLOTS {
                let n = if s < R0_PATH_SLOTS - p {
                    node(seed + 7000 + s as u64)
                } else {
                    get(
                        s - (R0_PATH_SLOTS - p),
                        (ti >> (s - (R0_PATH_SLOTS - p))) ^ 1,
                    )
                };
                out.extend(words(&n));
            }
        }
        assert_eq!(out.len(), arena_len(q));
        out
    }

    /// The bounded publics cut to the live OOD / shift widths `n` (the native layout).
    fn live(v: &[FEE], q: usize, max: usize, n: usize) -> Vec<FEE> {
        let mut out = v[..1 + n].to_vec();
        let mut at = 1 + max;
        out.extend_from_slice(&v[at..at + q]);
        at += q;
        for _ in 0..q {
            out.extend_from_slice(&v[at..at + 1 + n]);
            at += 1 + max;
        }
        out.extend_from_slice(&v[at..at + 2]);
        assert_eq!(at + 2, v.len());
        out
    }

    /// ★ D-ROUTE2-OPENINGS piece 10 (round 0's round body): ONE program at a data `(h, t)` runs
    /// round 0 after its sumcheck and equals the native round (`emit_chain`'s own functions at the
    /// true `(h, t)`: joint leaves, reversed tree bits, the `e_p` combine) on a host-replayed
    /// transcript at h 21..=27 and t 1..4: `γ_ood`, the OOD point, every query's fold, every
    /// shift power and point, the claim and the next draw. Junk in the dead blocks changes
    /// nothing; a changed live value and a changed nonce are refused. Mutants: `NoEqCombine` and
    /// `ShiftAtFoldPoint` each execute with another result.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn round_0s_body_at_a_data_shape_is_the_native_round() {
        let q = q0();
        let max = cases()
            .iter()
            .map(|(_, c)| c.schedule[1..].iter().sum::<usize>())
            .max()
            .unwrap();
        let (prog, brows) = bounded(Round0Mutation::Honest);
        let (nocomb, _) = bounded(Round0Mutation::NoEqCombine);
        let (atfold, _) = bounded(Round0Mutation::ShiftAtFoldPoint);
        print!("ROUND0 BODY Q {q}: bounded {brows} rows;");
        let (mut comb_moved, mut fold_moved) = (false, false);
        for (h, t) in [
            (21, 1),
            (21, 4),
            (22, 2),
            (23, 1),
            (23, 3),
            (24, 2),
            (24, 3),
            (25, 3),
            (26, 1),
            (26, 2),
            (27, 1),
            (27, 2),
            (27, 4),
        ] {
            let (nat, nrows, n) = native(h, t);
            print!(" ({h},{t}) native {nrows}");
            let a = fixture(h, t, 37 * h as u64 + t as u64);
            let want = publics(&nat, &a).unwrap_or_else(|e| panic!("native ({h},{t}): {e}"));
            let got = publics(&prog, &a).unwrap_or_else(|e| panic!("bounded ({h},{t}): {e}"));
            assert_eq!(live(&got, q, max, n), want, "({h},{t}): the native round");
            let base = 2 + 1 + 6 + 4 + 2 + 128 + 1 + 1 + 512 + 2;
            if t < R0_MAX_POLYS {
                let mut dead = a.clone();
                dead[base + t * R0_BLOCK + 5][0] += FE::one();
                assert_eq!(
                    publics(&prog, &dead).expect("dead junk"),
                    got,
                    "({h},{t}): dead"
                );
            }
            let mut bad = a.clone();
            bad[base + VALS * (q - 1) + t * R0_BLOCK - 1][0] += FE::one();
            assert!(
                publics(&nat, &bad).is_err() && publics(&prog, &bad).is_err(),
                "live value"
            );
            let mut bad = a.clone();
            bad[2 + 1 + 6 + 4 + 2 + 128 + 1][0] += FE::one();
            assert!(publics(&prog, &bad).is_err(), "({h},{t}): nonce");
            comb_moved |= publics(&nocomb, &a).is_ok_and(|x| x != got);
            fold_moved |= publics(&atfold, &a).is_ok_and(|x| x != got);
        }
        println!();
        assert!(comb_moved, "NoEqCombine executes another result");
        assert!(fold_moved, "ShiftAtFoldPoint executes another result");
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod final_hash_tests {
    use super::*;
    use crate::lfm::compiler::{LfmProgram, NUM_CHIPS, chip, chip_rows_of, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word, ext_word};
    use crate::tables::types::GoldilocksExtension;
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
    use crypto::hash::blake3::Blake3Std;

    type Host = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;

    fn ext(seed: u64) -> FEE {
        let f = |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
        FEE::new([f(1), f(2), f(3)])
    }

    /// (h, L, Q, d) of the final round at each F height (piece 1's oracle).
    fn finals() -> Vec<(usize, usize, usize, usize)> {
        (21..=27)
            .map(|h| {
                let config = crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)]);
                let c = chain_case(&config, h, 1);
                let (r, v) = c.final_at.expect("a final round");
                (h, 1 << v, c.queries[r], c.depth(r))
            })
            .collect()
    }

    fn builder() -> LfmBuilder {
        LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true)
    }

    fn prefix(b: &mut LfmBuilder) -> WhirTranscript {
        let mut tr = WhirTranscript::for_builder(b);
        let x = b.ext_const(&ext(0xFEED));
        tr.absorb_ext(b, x);
        let _ = tr.sample_ext(b);
        tr
    }

    fn rows(b: &LfmBuilder, from: usize) -> usize {
        let mut r = [0usize; NUM_CHIPS];
        for i in &b.instrs()[from..] {
            let (c, n) = chip_rows_of(i);
            r[c] += n;
        }
        r.iter().sum::<usize>() + 7 * r[chip::B3L]
    }

    fn position(b: &mut LfmBuilder, bits: &[crate::lfm::builder::Bit]) -> Felt {
        let zero = b.felt_const(FE::zero());
        bits.iter().enumerate().fold(zero, |acc, (i, bit)| {
            let w = b.felt_const(FE::from(1u64 << i));
            b.mul_add(bit.as_felt(), w, acc)
        })
    }

    /// Arena: h, 512 values, nonce, the tail's first pair (2). Bounded (`native = None`) or the
    /// native final round at `(L, Q, d)`; publishes every position then the tail's first draw.
    fn program(
        native: Option<(usize, usize, usize)>,
        mutation: FinalMutation,
    ) -> (LfmProgram, usize) {
        let fs = finals();
        let mut b = builder();
        let arena = b.declare_arena(1 + FINAL_MAX_VALUES as u32 + 1 + 2);
        let h = b.hint_felt(arena, 0);
        let values: Vec<Ext> = (0..FINAL_MAX_VALUES)
            .map(|j| b.hint_word(arena, 1 + j as u32).as_ext())
            .collect();
        let nonce = b.hint_felt(arena, 1 + FINAL_MAX_VALUES as u32);
        let tail: Vec<Ext> = (0..2)
            .map(|k| b.hint_word(arena, 2 + FINAL_MAX_VALUES as u32 + k).as_ext())
            .collect();
        let mut tr = prefix(&mut b);
        let mut from = b.instrs().len();
        let positions: Vec<Felt> = match native {
            None => {
                let oh = emit_value_onehot(&mut b, h, &(21..=27).collect::<Vec<_>>());
                let by =
                    |b: &mut LfmBuilder, key: &dyn Fn(&(usize, usize, usize, usize)) -> usize| {
                        let mut out: Vec<(usize, Felt)> = Vec::new();
                        for f in &fs {
                            let sel = oh.iter().find(|&&(x, _)| x == f.0).unwrap().1;
                            match out.iter_mut().find(|(k, _)| *k == key(f)) {
                                Some((_, s)) => *s = b.add(*s, sel),
                                None => out.push((key(f), sel)),
                            }
                        }
                        out.sort_by_key(|&(k, _)| k);
                        out
                    };
                let l_onehot = by(&mut b, &|f| f.1);
                let q_onehot = by(&mut b, &|f| f.2);
                let width = fs.iter().map(|f| f.3).max().unwrap();
                from = b.instrs().len();
                let _ = emit_final_hash(&mut b, &mut tr, &values, &l_onehot, nonce, 18, mutation);
                let bits = emit_final_draws(&mut b, &mut tr, &q_onehot, width, mutation);
                bits.iter().map(|q| position(&mut b, q)).collect()
            }
            Some((l, q, d)) => {
                for v in &values[..l] {
                    tr.absorb_ext(&mut b, *v);
                }
                crate::lfm::whir_transcript::emit_grind_check(&mut b, &mut tr, 18, nonce);
                (0..q)
                    .map(|_| {
                        let bits = tr.sample_u64_pow2(&mut b, d);
                        position(&mut b, &bits)
                    })
                    .collect()
            }
        };
        for v in &tail {
            tr.absorb_ext(&mut b, *v);
        }
        let next = tr.sample_ext(&mut b);
        let n = rows(&b, from);
        for p in &positions {
            b.public(p.as_cell());
        }
        b.public(next.as_cell());
        (compile(b.finish()), n)
    }

    /// A consistent arena at `h` (the host's nonce over the true segment); `junk` fills the
    /// slots past `L`.
    fn arena(h: usize, l: usize, junk: bool, seed: u64) -> Vec<LfmWord> {
        let values: Vec<FEE> = (0..FINAL_MAX_VALUES as u64)
            .map(|j| {
                if (j as usize) < l || junk {
                    ext(seed + j)
                } else {
                    FEE::zero()
                }
            })
            .collect();
        let mut host = Host::new(&[]);
        host.append_field_element(&ext(0xFEED));
        let _ = host.sample_field_element();
        for v in &values[..l] {
            host.append_field_element(v);
        }
        let nonce = crypto::grinding::generate_nonce_smallest::<Blake3Std>(&host.state(), 18)
            .expect("a nonce");
        let mut out = vec![base_word(FE::from(h as u64))];
        out.extend(values.iter().map(ext_word));
        out.push(base_word(FE::from(nonce)));
        out.push(ext_word(&ext(seed ^ 0x7A11)));
        out.push(ext_word(&ext(seed ^ 0x7A12)));
        out
    }

    fn publics(p: &LfmProgram, a: &[LfmWord]) -> Result<Vec<LfmWord>, String> {
        execute(p, &[a.to_vec()])
            .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
            .map_err(|e| format!("{e:?}"))
    }

    /// ★ D-ROUTE2-OPENINGS piece 6 (final hash, work and draws): ONE program absorbs the final
    /// round's L = 64 / 128 / 256 / 512 values (by h), checks the work and draws Q = 39 / 46
    /// positions, and equals the native final round at every F height: the live positions' low d
    /// bits and the tail's first draw (the snapshot after the live count). A changed live value
    /// and a changed nonce are refused; junk past L changes nothing. Mutants: the nonce left out
    /// of the query bytes, the nonce before the work seed, no work check, the widest length
    /// always, the last snapshot always (each refuses or moves an output somewhere).
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_final_round_at_a_data_length_is_the_native_round() {
        let (bounded, brows) = program(None, FinalMutation::Honest);
        print!("FINAL bounded {brows} rows;");
        let muts = [
            FinalMutation::NoNonceInQueries,
            FinalMutation::NonceBeforeSeed,
            FinalMutation::NoWork,
            FinalMutation::FixedLength,
            FinalMutation::LastSnapshot,
        ];
        let mutants: Vec<(FinalMutation, LfmProgram)> =
            muts.iter().map(|&m| (m, program(None, m).0)).collect();
        let mut caught = vec![false; muts.len()];
        for (h, l, q, d) in finals() {
            let (native, nrows) = program(Some((l, q, d)), FinalMutation::Honest);
            print!(
                " h {h} L {l} Q {q} native {nrows} ({:+})",
                brows as i64 - nrows as i64
            );
            let a = arena(h, l, false, 40 * h as u64);
            let want = publics(&native, &a).unwrap_or_else(|e| panic!("native h {h}: {e}"));
            let got = publics(&bounded, &a).unwrap_or_else(|e| panic!("bounded h {h}: {e}"));
            assert_eq!(want.len(), q + 1);
            for j in 0..q {
                let g = got[j][0].canonical() & ((1 << d) - 1);
                assert_eq!(FE::from(g), want[j][0], "h {h}: position {j}");
            }
            assert_eq!(got[got.len() - 1], want[q], "h {h}: the tail's first draw");
            let junk = publics(&bounded, &arena(h, l, true, 40 * h as u64))
                .unwrap_or_else(|e| panic!("junk h {h}: {e}"));
            assert_eq!(junk, got, "h {h}: values past L are normalized");
            let mut bad = a.clone();
            bad[l][0] += FE::one();
            assert!(
                publics(&bounded, &bad).is_err(),
                "h {h}: a changed live value"
            );
            assert!(publics(&native, &bad).is_err());
            let mut bad = a.clone();
            bad[1 + FINAL_MAX_VALUES][0] += FE::one();
            assert!(publics(&bounded, &bad).is_err(), "h {h}: a changed nonce");
            for (k, (m, p)) in mutants.iter().enumerate() {
                let moved = match publics(p, &a) {
                    Err(_) => true,
                    Ok(x) => x != got,
                };
                let lax = *m == FinalMutation::NoWork && publics(p, &bad).is_ok();
                caught[k] |= moved || lax;
            }
        }
        println!();
        for (k, m) in muts.iter().enumerate() {
            assert!(caught[k], "{m:?} is load-bearing");
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod final_eval_tests {
    use super::successor_tests::{
        Host, Node, builder, cases, config, ext, leaf_digests, node, parent, prefix, publics,
        root_of, rows, words,
    };
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::edsl::WrapDigest;
    use crate::lfm::merkle_cap::CapCells;
    use crate::lfm::whir_chain::{ChainRoundWires, ChainShape, QueryOpening, RoundNonces};
    use crate::lfm::whir_open::{BlockValues, RootLanes, Siblings, TreeAuth};
    use crate::lfm::word::{LfmWord, base_word, ext_word};
    use crate::tables::types::GoldilocksField;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::hash::blake3::Blake3Std;
    use multilinear::whir::Domain;
    use std::collections::BTreeMap;

    const QMAX: usize = 57;
    const CAP_START: usize = 1 + 512 + 1 + 4;
    const CAP_WORDS: usize = 2 * (1 << SITE_CAP) + 2;

    fn final_cases() -> Vec<(usize, ChainCase)> {
        let h = SHORT_F_MIN_HEIGHT;
        std::iter::once((h, chain_case(&config(h), h, 1)))
            .chain(cases())
            .collect()
    }

    /// (h, r, v, L, Q, d, D, k) of the final round at each F height.
    #[allow(clippy::type_complexity)]
    fn finals() -> Vec<(usize, usize, usize, usize, usize, usize, usize, usize)> {
        final_cases()
            .into_iter()
            .map(|(h, c)| {
                let (r, v) = c.final_at.unwrap();
                (
                    h,
                    r,
                    v,
                    1 << v,
                    c.queries[r],
                    c.depth(r),
                    c.domain_log[r],
                    c.schedule[r],
                )
            })
            .collect()
    }

    fn pmax() -> usize {
        finals().iter().map(|f| f.5).max().unwrap() - SITE_CAP
    }

    /// The native encoding of `values` (Mle order) at `y`: the Möbius transform, bit-reversed
    /// exponents, Horner (`emit_power_coefficients` + `horner_ext`, on the host).
    fn host_encoding(values: &[FEE], y: FE) -> FEE {
        let n = values.len().trailing_zeros() as usize;
        let mut c = values.to_vec();
        for bit in 0..n {
            for i in 0..c.len() {
                if i & (1 << bit) != 0 {
                    c[i] = c[i] - c[i ^ (1 << bit)];
                }
            }
        }
        let mut by_power = c.clone();
        for (i, x) in c.into_iter().enumerate() {
            let e = if n == 0 {
                0
            } else {
                i.reverse_bits() >> (usize::BITS as usize - n)
            };
            by_power[e] = x;
        }
        let y = FEE::new([y, FE::zero(), FE::zero()]);
        by_power
            .iter()
            .rev()
            .fold(FEE::zero(), |acc, c| acc * y + *c)
    }

    struct Cells {
        h: Felt,
        values: Vec<Ext>,
        nonce: Felt,
        alphas: Vec<Ext>,
        late: (Vec<WrapDigest>, WrapDigest),
        early: (Vec<WrapDigest>, WrapDigest),
        blocks: Vec<Vec<Ext>>,
        sibs: Vec<Vec<WrapDigest>>,
        tail: Vec<Ext>,
    }

    fn arena_len() -> u32 {
        (CAP_START + 2 * CAP_WORDS + 16 * QMAX + 2 * QMAX * pmax() + 2) as u32
    }

    fn hint(b: &mut LfmBuilder) -> Cells {
        let pmax = pmax();
        let arena = b.declare_arena(arena_len());
        let mut at = 0u32;
        let mut w = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(arena, at - 1)
        };
        let h = Felt(w(b).0);
        let values = (0..512).map(|_| w(b).as_ext()).collect();
        let nonce = Felt(w(b).0);
        let alphas = (0..4).map(|_| w(b).as_ext()).collect();
        let mut cap = || {
            let leaves = (0..1 << SITE_CAP)
                .map(|_| WrapDigest::from_pair(w(b), w(b)))
                .collect();
            (leaves, WrapDigest::from_pair(w(b), w(b)))
        };
        let late = cap();
        let early = cap();
        let blocks = (0..QMAX)
            .map(|_| (0..16).map(|_| w(b).as_ext()).collect())
            .collect();
        let sibs = (0..QMAX)
            .map(|_| {
                (0..pmax)
                    .map(|_| WrapDigest::from_pair(w(b), w(b)))
                    .collect()
            })
            .collect();
        let tail = (0..2).map(|_| w(b).as_ext()).collect();
        Cells {
            h,
            values,
            nonce,
            alphas,
            late,
            early,
            blocks,
            sibs,
            tail,
        }
    }

    fn bounded(mutation: FinalMutation) -> (LfmProgram, usize) {
        let mut b = builder();
        let c = hint(&mut b);
        let late_lanes = RootLanes::unpack(&mut b, c.late.1);
        let late = CapCells::authenticate_at(&mut b, &c.late.0, SITE_CAP, late_lanes.words());
        let early_lanes = RootLanes::unpack(&mut b, c.early.1);
        let early = CapCells::authenticate_at(&mut b, &c.early.0, SITE_CAP, early_lanes.words());
        let cases = final_cases();
        let heights: Vec<_> = cases.iter().map(|&(h, _)| h).collect();
        let oh = emit_value_onehot(&mut b, c.h, &heights);
        let setup = emit_final_setup(&mut b, &oh, &cases, 18);
        let mut tr = prefix(&mut b);
        let from = b.instrs().len();
        let w = FinalWires {
            values: &c.values,
            nonce: c.nonce,
            blocks: &c.blocks,
            siblings: &c.sibs,
        };
        let _ = emit_final_body(
            &mut b,
            &mut tr,
            &w,
            &setup,
            &late,
            Some(&early),
            &c.alphas,
            mutation,
        );
        let n = rows(&b, from);
        for v in &c.tail {
            tr.absorb_ext(&mut b, *v);
        }
        let next = tr.sample_ext(&mut b);
        b.public(next.as_cell());
        (compile(b.finish()), n)
    }

    fn native(h: usize) -> (LfmProgram, usize) {
        let (_, r, v, l, q, d, dl, k) = *finals().iter().find(|f| f.0 == h).unwrap();
        let config = config(h);
        let shape = ChainShape::new(&config, h);
        let mut b = builder();
        let c = hint(&mut b);
        let (leaves, root) = if r == 1 { &c.early } else { &c.late };
        let lanes = RootLanes::unpack(&mut b, *root);
        let cur = CapCells::authenticate_at(&mut b, leaves, SITE_CAP, lanes.words());
        let mut tr = prefix(&mut b);
        let from = b.instrs().len();
        for x in &c.values[..l] {
            tr.absorb_ext(&mut b, *x);
        }
        crate::lfm::whir_transcript::emit_grind_check(&mut b, &mut tr, 18, c.nonce);
        let openings: Vec<QueryOpening<'_>> = (0..q)
            .map(|j| QueryOpening {
                values: BlockValues::Ext(&c.blocks[j]),
                siblings: Siblings::Child(&c.sibs[j][..d - SITE_CAP]),
            })
            .collect();
        let round = ChainRoundWires {
            sumcheck: &[],
            next_root: None,
            ood_value: None,
            nonces: RoundNonces {
                folding: None,
                ood: None,
                query: Some(c.nonce),
            },
            current: &openings,
            next: &[],
            current_cap: &[],
            next_cap: &[],
            final_poly: &c.values[..l],
        };
        let current_domain = Domain::<GoldilocksField>::new(dl).unwrap();
        let mut next_domain = current_domain.clone();
        for _ in 0..k {
            next_domain = next_domain.squared().unwrap();
        }
        crate::lfm::whir_chain::emit_final_poly_phase(
            &mut b,
            &mut tr,
            &round,
            &shape,
            r,
            &current_domain,
            &next_domain,
            &c.alphas,
            &[TreeAuth::Cap(cur)],
            v,
        );
        let n = rows(&b, from);
        for x in &c.tail {
            tr.absorb_ext(&mut b, *x);
        }
        let next = tr.sample_ext(&mut b);
        b.public(next.as_cell());
        (compile(b.finish()), n)
    }

    /// A consistent arena at `h`: the host's nonce and positions; each live query's block is the
    /// encoding at its point sixteen times (a constant block folds to itself at any challenge);
    /// a sparse current tree at depth d; dead queries' wires zero.
    fn fixture(h: usize, seed: u64) -> Vec<LfmWord> {
        let (_, r, _, l, q, d, dl, k) = *finals().iter().find(|f| f.0 == h).unwrap();
        let pmax = pmax();
        let p = d - SITE_CAP;
        let values: Vec<FEE> = (0..512u64)
            .map(|j| {
                if (j as usize) < l {
                    ext(seed + j)
                } else {
                    FEE::zero()
                }
            })
            .collect();
        let mut host = Host::new(&[]);
        host.append_field_element(&ext(0xFEED));
        let _ = host.sample_field_element();
        for v in &values[..l] {
            host.append_field_element(v);
        }
        let nonce = crypto::grinding::generate_nonce_smallest::<Blake3Std>(&host.state(), 18)
            .expect("a nonce");
        host.append_bytes(&nonce.to_be_bytes());
        let qs: Vec<u64> = (0..q).map(|_| host.sample_u64(1 << d)).collect();
        let mut omega = Domain::<GoldilocksField>::new(dl).unwrap();
        for _ in 0..k {
            omega = omega.squared().unwrap();
        }
        let g = *omega.generator();
        let blocks: Vec<Vec<FEE>> = (0..QMAX)
            .map(|j| {
                if j < q {
                    vec![host_encoding(&values[..l], g.pow(qs[j])); 16]
                } else {
                    vec![FEE::zero(); 16]
                }
            })
            .collect();
        let leaves = leaf_digests(&blocks[..q]);
        let default =
            |lv: usize, i: u64| node(seed ^ ((lv as u64 + 1) << 48) ^ i.wrapping_mul(0x9E37));
        let mut levels: Vec<BTreeMap<u64, Node>> =
            vec![qs.iter().copied().zip(leaves.iter().copied()).collect()];
        for lv in 0..p {
            let cur = &levels[lv];
            let mut next = BTreeMap::new();
            for &i in cur.keys() {
                let par = i >> 1;
                if next.contains_key(&par) {
                    continue;
                }
                let get = |x: u64| cur.get(&x).copied().unwrap_or_else(|| default(lv, x));
                next.insert(par, parent(&get(2 * par), &get(2 * par + 1)));
            }
            levels.push(next);
        }
        let get = |lv: usize, x: u64| {
            levels[lv]
                .get(&x)
                .copied()
                .unwrap_or_else(|| default(lv, x))
        };
        let cap: Vec<Node> = (0..1 << SITE_CAP).map(|i| get(p, i)).collect();
        let decoy = vec![node(seed ^ 0xDECA_FBAD); 1 << SITE_CAP];
        let caps = if r == 1 {
            [&decoy, &cap]
        } else {
            [&cap, &decoy]
        };
        let mut out = vec![base_word(FE::from(h as u64))];
        out.extend(values.iter().map(ext_word));
        out.push(base_word(FE::from(nonce)));
        out.extend((0..4).map(|i| ext_word(&ext(seed ^ (0xA1 + i)))));
        for cap in caps {
            for n in cap {
                out.extend(words(n));
            }
            out.extend(words(&root_of(cap)));
        }
        for blk in &blocks {
            out.extend(blk.iter().map(ext_word));
        }
        for j in 0..QMAX {
            for lv in 0..pmax {
                let n = if j < q && lv < p {
                    get(lv, (qs[j] >> lv) ^ 1)
                } else if j < q {
                    node(seed + 7000 + lv as u64)
                } else {
                    [0u8; 32]
                };
                out.extend(words(&n));
            }
        }
        out.push(ext_word(&ext(seed ^ 0x7A11)));
        out.push(ext_word(&ext(seed ^ 0x7A12)));
        assert_eq!(out.len() as u32, arena_len());
        out
    }

    /// ★ D-ROUTE2-OPENINGS piece 7 (final evaluation): ONE program runs the final round at a data
    /// h (L 32..512 by v, Q 39 / 46 / 57) and equals the native final round (`emit_final_poly_phase` at
    /// the true h): both execute on a consistent final message and openings, and the tail's first
    /// draw agrees. A changed live block value is refused by both. Mutants: no tiling (refuses at
    /// some v < 9), a dead query's encoding check ungated (refuses at Q = 39).
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_final_evaluation_at_a_data_height_is_the_native_one() {
        let (prog, brows) = bounded(FinalMutation::Honest);
        let notile = bounded(FinalMutation::NoTiling).0;
        let ungated = bounded(FinalMutation::UngatedDeadQuery).0;
        print!("FINALEVAL bounded {brows} rows;");
        let (mut tile_caught, mut gate_caught) = (false, false);
        for f in finals() {
            let h = f.0;
            let (nat, nrows) = native(h);
            print!(
                " h {h} v {} Q {} native {nrows} ({:+})",
                f.2,
                f.4,
                brows as i64 - nrows as i64
            );
            let a = fixture(h, 50 * h as u64);
            let want = publics(&nat, &a).unwrap_or_else(|e| panic!("native h {h}: {e}"));
            let got = publics(&prog, &a).unwrap_or_else(|e| panic!("bounded h {h}: {e}"));
            assert_eq!(got, want, "h {h}: the tail's first draw");
            let mut bad = a.clone();
            let at = CAP_START + 2 * CAP_WORDS + 16 * (f.4 - 1) + 5;
            bad[at][0] += FE::one();
            assert!(publics(&nat, &bad).is_err() && publics(&prog, &bad).is_err());
            bad.clone_from(&a);
            bad[CAP_START..CAP_START + 2 * CAP_WORDS].rotate_left(CAP_WORDS);
            assert!(publics(&prog, &bad).is_err(), "h {h}: wrong final cap");
            tile_caught |= publics(&notile, &a).is_err();
            gate_caught |= publics(&ungated, &a).is_err();
        }
        println!();
        assert!(tile_caught, "NoTiling is load-bearing");
        assert!(gate_caught, "UngatedDeadQuery is load-bearing");
    }

    /// Arena: h, 512 values, claim, 9 × 2 tail messages. Bounded (`None`) or native at `v`;
    /// publishes the residual, the final values' MLE at the tail point, and the next draw (read
    /// straight off the outgoing buffer).
    fn tail_program(native: Option<usize>, mutation: TailMutation) -> LfmProgram {
        let mut b = builder();
        let arena = b.declare_arena(1 + 512 + 1 + 18);
        let h = b.hint_felt(arena, 0);
        let values: Vec<Ext> = (0..512)
            .map(|j| b.hint_word(arena, 1 + j).as_ext())
            .collect();
        let claim = b.hint_word(arena, 513).as_ext();
        let msgs: Vec<Vec<Ext>> = (0..TAIL_SLOTS as u32)
            .map(|j| {
                (0..2)
                    .map(|k| b.hint_word(arena, 514 + 2 * j + k).as_ext())
                    .collect()
            })
            .collect();
        let mut tr = prefix(&mut b);
        let (claim, f) = match native {
            None => {
                let fs = finals();
                let heights: Vec<_> = fs.iter().map(|f| f.0).collect();
                let oh = emit_value_onehot(&mut b, h, &heights);
                let v_onehot =
                    emit_grouped_onehot(&mut b, &oh, |h| fs.iter().find(|f| f.0 == h).map(|f| f.2));
                let tail = emit_tail(&mut b, &mut tr, claim, &msgs, &v_onehot, mutation);
                let tiled = emit_tile_values(&mut b, &values, &v_onehot, false);
                let f = crate::lfm::whir_chain::emit_mle_eval(&mut b, &tiled, &tail.point);
                (tail.claim, f)
            }
            Some(v) => {
                let mut claim = claim;
                let mut point = Vec::new();
                for m in &msgs[..v] {
                    for x in m {
                        tr.absorb_ext(&mut b, *x);
                    }
                    let c = tr.sample_ext(&mut b);
                    claim = crate::lfm::whir_poly::emit_sumcheck_round(&mut b, claim, m, c);
                    point.push(c);
                }
                let f = crate::lfm::whir_chain::emit_mle_eval(&mut b, &values[..1 << v], &point);
                (claim, f)
            }
        };
        let next = tr.sample_ext(&mut b);
        for x in [claim, f, next] {
            b.public(x.as_cell());
        }
        compile(b.finish())
    }

    fn tail_arena(h: usize, v: usize, junk_dead: bool) -> Vec<LfmWord> {
        let mut out = vec![base_word(FE::from(h as u64))];
        out.extend((0..512u64).map(|j| {
            ext_word(&if (j as usize) < 1 << v {
                ext(h as u64 * 1000 + j)
            } else {
                FEE::zero()
            })
        }));
        out.push(ext_word(&ext(0xC1A1)));
        for j in 0..TAIL_SLOTS {
            for k in 0..2 {
                let x = if j < v {
                    ext(h as u64 * 77 + 2 * j as u64 + k)
                } else if junk_dead {
                    ext(5)
                } else {
                    FEE::zero()
                };
                out.push(ext_word(&x));
            }
        }
        out
    }

    /// ★ D-ROUTE2-OPENINGS piece 7 (tail replay): ONE program replays the tail's v = 6..9
    /// messages (v by h) and equals the native tail at every F height: the residual, the final
    /// values' MLE at the tail point (tiled values, zero fillers past v) and the next draw read
    /// off the outgoing buffer. Junk in a dead message is refused. Mutants: a dead message
    /// advancing the transcript, no dead-zero rule (junk executes).
    #[test]
    fn the_counted_tail_is_the_native_tail() {
        let honest = tail_program(None, TailMutation::Honest);
        let muts = [TailMutation::DeadAdvances, TailMutation::NoDeadZero];
        let progs: Vec<LfmProgram> = muts.iter().map(|&m| tail_program(None, m)).collect();
        let mut caught = [false; 2];
        for f in finals() {
            let (h, v) = (f.0, f.2);
            let a = tail_arena(h, v, false);
            let want = publics(&tail_program(Some(v), TailMutation::Honest), &a).unwrap();
            let got = publics(&honest, &a).unwrap_or_else(|e| panic!("h {h}: {e}"));
            assert_eq!(got, want, "h {h} v {v}");
            let junk = tail_arena(h, v, true);
            if v < TAIL_SLOTS {
                assert!(
                    publics(&honest, &junk).is_err(),
                    "h {h}: junk in a dead message"
                );
            }
            for (k, p) in progs.iter().enumerate() {
                let moved = match publics(p, &a) {
                    Err(_) => true,
                    Ok(x) => x != got,
                };
                let lax = muts[k] == TailMutation::NoDeadZero
                    && v < TAIL_SLOTS
                    && publics(p, &junk).is_ok();
                caught[k] |= moved || lax;
            }
        }
        for (k, m) in muts.iter().enumerate() {
            assert!(caught[k], "{m:?} is load-bearing");
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod suffix_eq_tests {
    use super::successor_tests::{builder, config, ext, publics};
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::word::{LfmWord, base_word, ext_word};

    /// (h, first live, optional live, v) per F height.
    fn shapes() -> Vec<(usize, bool, bool, usize)> {
        (SHORT_F_MIN_HEIGHT..=OPENING_STACK_CAP)
            .map(|h| {
                let c = chain_case(&config(h), h, 1);
                (
                    h,
                    c.site_round(Site::First).is_some(),
                    c.site_round(Site::Optional).is_some(),
                    c.final_at.unwrap().1,
                )
            })
            .collect()
    }

    const STARTS: [SuffixStart; 3] = [
        SuffixStart::AfterRound0,
        SuffixStart::AfterFirst,
        SuffixStart::AfterOptional,
    ];

    /// The native suffix (slot indices) for a claim entering at `start`, or `None` (the
    /// optional round inert: no claim enters after it).
    fn native_slots(start: SuffixStart, first: bool, opt: bool, v: usize) -> Option<Vec<usize>> {
        let r1 = 0..4;
        let o = 4..8;
        let f = 8..12;
        let t = 12..12 + v;
        let mut out: Vec<usize> = Vec::new();
        match start {
            SuffixStart::AfterRound0 if first => out.extend(r1),
            SuffixStart::AfterFirst if !first => return None,
            SuffixStart::AfterOptional if !opt => return None,
            _ => {}
        }
        if opt && start != SuffixStart::AfterOptional {
            out.extend(o);
        }
        out.extend(f);
        out.extend(t);
        Some(out)
    }

    /// Arena: h, z, 21 slot challenges. Bounded: publishes the three starts' eq; native at
    /// `(first, opt, v)`: the live starts' `emit_eq_eval` (dead starts publish zero).
    fn program(native: Option<(bool, bool, usize)>, mutation: SuffixMutation) -> LfmProgram {
        let mut b = builder();
        let arena = b.declare_arena(2 + 21);
        let h = b.hint_felt(arena, 0);
        let z = b.hint_word(arena, 1).as_ext();
        let alphas: Vec<Ext> = (0..21)
            .map(|j| b.hint_word(arena, 2 + j).as_ext())
            .collect();
        let mut powers = vec![z];
        for i in 0..21 {
            let s = b.emul(powers[i], powers[i]);
            powers.push(s);
        }
        let zero = b.ext_const(&FEE::zero());
        let outs: Vec<Ext> = match native {
            None => {
                let oh = emit_value_onehot(
                    &mut b,
                    h,
                    &(SHORT_F_MIN_HEIGHT..=OPENING_STACK_CAP).collect::<Vec<_>>(),
                );
                let sh = shapes();
                let first = oh
                    .iter()
                    .filter(|&&(x, _)| sh.iter().any(|s| s.0 == x && s.1))
                    .fold(b.felt_const(FE::zero()), |acc, &(_, s)| b.add(acc, s));
                let opt = oh
                    .iter()
                    .filter(|&&(x, _)| sh.iter().any(|s| s.0 == x && s.2))
                    .fold(b.felt_const(FE::zero()), |acc, &(_, s)| b.add(acc, s));
                let v_onehot =
                    emit_grouped_onehot(&mut b, &oh, |x| sh.iter().find(|s| s.0 == x).map(|s| s.3));
                let slots = emit_suffix_slots(&mut b, &alphas, Some(first), Some(opt), &v_onehot);
                STARTS
                    .iter()
                    .map(|&s| emit_suffix_eq(&mut b, &powers, s, &slots, mutation))
                    .collect()
            }
            Some((first, opt, v)) => STARTS
                .iter()
                .map(|&s| match native_slots(s, first, opt, v) {
                    None => zero,
                    Some(idx) => {
                        let a: Vec<Ext> = idx.iter().map(|&i| alphas[i]).collect();
                        crate::lfm::whir_poly::emit_eq_eval(&mut b, &powers[..a.len()], &a)
                    }
                })
                .collect(),
        };
        for x in outs {
            b.public(x.as_cell());
        }
        compile(b.finish())
    }

    /// ★ D-ROUTE2-OPENINGS piece 7 (the chain's later weights at data length): ONE program
    /// evaluates `eq(P, α_suffix)` for a claim entering after round 0, round 1 or the optional
    /// round, with the 21 challenge slots at fixed places, and equals the native `emit_eq_eval`
    /// over the native suffix at every F height, including a round-1 final and its five-message
    /// tail. Junk in inactive slots does not change the checked suffixes.
    #[test]
    fn a_suffix_eq_at_a_data_height_is_the_native_eq() {
        let honest = program(None, SuffixMutation::Honest);
        let noshift = program(None, SuffixMutation::NoShift);
        let deadf = program(None, SuffixMutation::DeadFactors);
        let (mut c1, mut c2) = (false, false);
        for (h, first, opt, v) in shapes() {
            let arena = |junk: bool| -> Vec<LfmWord> {
                let mut a = vec![base_word(FE::from(h as u64)), ext_word(&ext(0x2E))];
                a.extend((0..21u64).map(|j| {
                    let dead = j < 4 && !first || (4..8).contains(&j) && !opt || j >= 12 + v as u64;
                    ext_word(&if dead && !junk {
                        FEE::zero()
                    } else {
                        ext(h as u64 * 31 + j)
                    })
                }));
                a
            };
            let a = arena(false);
            let want =
                publics(&program(Some((first, opt, v)), SuffixMutation::Honest), &a).unwrap();
            let got = publics(&honest, &a).unwrap();
            for (k, s) in STARTS.iter().enumerate() {
                if native_slots(*s, first, opt, v).is_some() {
                    assert_eq!(got[k], want[k], "h {h} {s:?}");
                }
            }
            let junk = publics(&honest, &arena(true)).unwrap();
            for (k, s) in STARTS.iter().enumerate() {
                if native_slots(*s, first, opt, v).is_some() {
                    assert_eq!(junk[k], got[k], "h {h} {s:?}: dead slots ignored");
                }
            }
            c1 |= publics(&noshift, &a).unwrap()[..2] != got[..2];
            c2 |= publics(&deadf, &arena(true)).unwrap() != junk;
        }
        assert!(c1, "NoShift is load-bearing");
        assert!(c2, "DeadFactors is load-bearing");
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod stream_tests {
    use super::successor_tests::{builder, ext, prefix, publics};
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::word::{LfmWord, base_word, ext_word};

    /// 32 + 24·64 = 1,568 bytes: the chain crosses the 1,024-byte chunk boundary (at n = 42).
    const NMAX: usize = 64;

    /// Arena: count, the stream (NMAX), the block unary. Bounded (`native = None`) or the native
    /// absorb of the first `n`; publishes the draw and the next one.
    fn program(native: Option<usize>, mutation: StreamMutation) -> LfmProgram {
        let blocks = stream_blocks(NMAX);
        let mut b = builder();
        let arena = b.declare_arena((1 + NMAX + blocks) as u32);
        let count = b.hint_felt(arena, 0);
        let stream: Vec<Ext> = (0..NMAX)
            .map(|i| b.hint_word(arena, 1 + i as u32).as_ext())
            .collect();
        let _full: Vec<Felt> = (0..blocks)
            .map(|k| b.hint_felt(arena, (1 + NMAX + k) as u32))
            .collect();
        let mut tr = prefix(&mut b);
        let gamma = match native {
            None => emit_stream_absorb(&mut b, &mut tr, &stream, count, mutation),
            Some(n) => {
                for v in &stream[..n] {
                    tr.absorb_ext(&mut b, *v);
                }
                tr.sample_ext(&mut b)
            }
        };
        let next = tr.sample_ext(&mut b);
        b.public(gamma.as_cell());
        b.public(next.as_cell());
        compile(b.finish())
    }

    /// The final block's index for `n` values after the 32-byte seed.
    fn final_block(n: usize) -> usize {
        3 * (n / 8) + STREAM_FINAL_AT[n % 8] as usize
    }

    /// `n` live values, junk past them (raw unobserved padding), the unary `[k < f]`.
    fn arena(n: usize, seed: u64, junk: bool) -> Vec<LfmWord> {
        let blocks = stream_blocks(NMAX);
        let f = final_block(n);
        let mut out = vec![base_word(FE::from(n as u64))];
        for i in 0..NMAX {
            out.push(ext_word(&if i < n || junk {
                ext(seed + i as u64)
            } else {
                FEE::zero()
            }));
        }
        for k in 0..blocks {
            out.push(base_word(FE::from(u64::from(k < f))));
        }
        out
    }

    /// ★ D-ROUTE2-OPENINGS piece 8c: ONE program appends the first `n` of a native-ordered stream
    /// and draws, for every n = 2..=64 (all eight residues of n mod 8, both sides of the 1,024-byte
    /// chunk boundary, and the widest stream),
    /// equal to the native transcript appending those `n` values (the draw and the next one off
    /// the buffer); junk past `n` changes nothing (masked final block; dead blocks feed only
    /// unread compressions: item 5, no zeroing and no block unary); n = 0 and n = 1 are refused.
    /// Mutants: the widest count, a full final block, the final block read one block late or
    /// early, the final compression without ROOT, no mask on the final block.
    #[test]
    fn a_stream_absorb_of_data_length_is_the_native_absorb() {
        let honest = program(None, StreamMutation::Honest);
        let muts = [
            StreamMutation::FixedCount,
            StreamMutation::FullFinal,
            StreamMutation::LateBlock,
            StreamMutation::EarlyBlock,
            StreamMutation::NoRootFlag,
            StreamMutation::NoMask,
            StreamMutation::LateCv,
            StreamMutation::LateRaw,
            StreamMutation::EarlyCv,
            StreamMutation::EarlyRaw,
            StreamMutation::WrongQuotient,
            StreamMutation::WrongResidue,
        ];
        let progs: Vec<LfmProgram> = muts.iter().map(|&m| program(None, m)).collect();
        let mut caught = [false; 12];
        // Mutants caught by an execution that SUCCEEDS with a different draw (not a refusal).
        let mut moved = [false; 12];
        let mut residues = [false; 8];
        for n in 2..=NMAX {
            let a = arena(n, 100 * n as u64, false);
            let want = publics(&program(Some(n), StreamMutation::Honest), &a).unwrap();
            let got = publics(&honest, &a).unwrap_or_else(|e| panic!("n {n}: {e}"));
            assert_eq!(got, want, "n {n}");
            residues[n % 8] = true;
            let junk = arena(n, 100 * n as u64, true);
            assert_eq!(
                publics(&honest, &junk).unwrap_or_else(|e| panic!("junk n {n}: {e}")),
                got,
                "n {n}: junk past the count"
            );
            for (k, p) in progs.iter().enumerate() {
                let x = if muts[k] == StreamMutation::NoMask {
                    &junk
                } else {
                    &a
                };
                let r = publics(p, x);
                caught[k] |= r.as_ref().map_or(true, |x| *x != got);
                moved[k] |= r.as_ref().is_ok_and(|x| *x != got);
            }
        }
        assert!(residues.iter().all(|&r| r), "every residue");
        for n in [0usize, 1] {
            let mut a = arena(2, 7, false);
            a[0] = base_word(FE::from(n as u64));
            assert!(publics(&honest, &a).is_err(), "n {n} refused");
        }
        for (k, m) in muts.iter().enumerate() {
            assert!(caught[k], "{m:?} is load-bearing");
            println!(
                "STREAM mutant {m:?}: moves a successful execution: {}",
                moved[k]
            );
        }
        // Each of the cv / raw reads alone moves a successful execution (independent lookups).
        for m in [
            StreamMutation::LateCv,
            StreamMutation::LateRaw,
            StreamMutation::EarlyCv,
            StreamMutation::EarlyRaw,
        ] {
            let k = muts.iter().position(|x| *x == m).unwrap();
            assert!(moved[k], "{m:?} alone moves the draw");
        }
        // FixedCount with consistent metadata for the widest count executes and differs.
        let fixed = &progs[0];
        let a = arena(5, 33, false);
        let want = publics(&honest, &a).unwrap();
        let mut wide = arena(NMAX, 33, false);
        wide[0] = base_word(FE::from(5u64));
        let got = publics(fixed, &wide).expect("FixedCount executes on the widest unary");
        assert_ne!(got, want, "FixedCount hashes the widest stream");
        println!(
            "STREAM program {} instructions (NMAX {NMAX})",
            honest.instrs.len()
        );
    }

    /// Review R-ROUTE2-8C (count domain): the count is bound to `0 ≤ count ≤ NMAX` and `≥ 2`, not
    /// only by its low bits. Refused: cap + 1; a count whose low bits alias 2 (`2 + 2^nbits`);
    /// count 0 (the lower bound alone refuses it); count 1. Mutants (each a SUCCESSFUL execution
    /// where honest refuses): `TruncateCount` (the alias hashes 2 values; cap + 1 hashes padding),
    /// `NoLowerBound` (count 0 and 1 execute). `WrongQuotient` / `WrongResidue` (the final
    /// block's index at the wrong place) execute and move the draw (no unary to catch them).
    #[test]
    fn a_stream_count_outside_its_domain_is_refused() {
        let honest = program(None, StreamMutation::Honest);
        let truncate = program(None, StreamMutation::TruncateCount);
        let no_lower = program(None, StreamMutation::NoLowerBound);
        let nbits = 3 + (usize::BITS - NMAX.leading_zeros()) as usize;
        // cap + 1: the unary of its (low-bit) final block.
        let over = NMAX + 1;
        let mut a = arena(NMAX, 9, true);
        a[0] = base_word(FE::from(over as u64));
        let blocks = stream_blocks(NMAX);
        let f = final_block(over).min(blocks);
        for k in 0..blocks {
            a[1 + NMAX + k] = base_word(FE::from(u64::from(k < f)));
        }
        assert!(publics(&honest, &a).is_err(), "cap + 1 refused");
        assert!(
            publics(&truncate, &a).is_ok(),
            "TruncateCount: cap + 1 executes"
        );
        // The alias of 2 at 2^nbits.
        let two = arena(2, 11, false);
        let want = publics(&honest, &two).unwrap();
        let mut alias = two.clone();
        alias[0] = base_word(FE::from(2 + (1u64 << nbits)));
        assert!(publics(&honest, &alias).is_err(), "the alias of 2 refused");
        assert_eq!(
            publics(&truncate, &alias).expect("TruncateCount: the alias executes"),
            want,
            "TruncateCount: the alias hashes two values"
        );
        // A wrong final-block index from the count: executes and moves the draw (n = 20).
        let n = 20;
        let good = arena(n, 13, false);
        let want = publics(&honest, &good).unwrap();
        for m in [StreamMutation::WrongQuotient, StreamMutation::WrongResidue] {
            let got = publics(&program(None, m), &good);
            assert!(
                got.as_ref().map_or(true, |x| *x != want),
                "{m:?} moves the draw"
            );
        }
        // Count 0 under an all-zero unary, and count 1 (f = 0 for both).
        for c in [0u64, 1] {
            let mut a = arena(2, 17, false);
            a[0] = base_word(FE::from(c));
            for k in 0..blocks {
                a[1 + NMAX + k] = base_word(FE::zero());
            }
            assert!(publics(&honest, &a).is_err(), "count {c} refused");
            assert!(
                publics(&no_lower, &a).is_ok(),
                "NoLowerBound: count {c} executes"
            );
        }
    }

    /// Rows (lean rounds at 8 a compression) of the bounded stream absorb at a capacity and of
    /// the native absorb of `n` values (absorbs and the draw).
    fn price(cap: usize, native: Option<usize>) -> usize {
        let mut b = builder();
        let blocks = stream_blocks(cap);
        let arena = b.declare_arena((1 + cap + blocks) as u32);
        let count = b.hint_felt(arena, 0);
        let stream: Vec<Ext> = (0..cap)
            .map(|i| b.hint_word(arena, 1 + i as u32).as_ext())
            .collect();
        let _full: Vec<Felt> = (0..blocks)
            .map(|k| b.hint_felt(arena, (1 + cap + k) as u32))
            .collect();
        let mut tr = prefix(&mut b);
        let from = b.instrs().len();
        match native {
            None | Some(0) => {
                let _ = emit_stream_absorb(&mut b, &mut tr, &stream, count, StreamMutation::Honest);
            }
            Some(n) => {
                for v in &stream[..n] {
                    tr.absorb_ext(&mut b, *v);
                }
                let _ = tr.sample_ext(&mut b);
            }
        }
        super::successor_tests::rows(&b, from)
    }

    /// The stream absorb's price at the census's capacities (F 10,240 under the bank's word cap,
    /// P 595, W 340) against the native absorb at the 51 statements' column counts (F min 10,
    /// median 2,167, mean 2,198, max 7,697; P 527..579; W 215..231).
    #[test]
    fn the_stream_absorb_price() {
        for (class, cap, ns) in [
            ('F', 10_240usize, vec![10usize, 2_167, 2_198, 7_697, 10_240]),
            ('P', 595, vec![527, 557, 579]),
            ('W', 340, vec![215, 218, 231]),
        ] {
            let bounded = price(cap, None);
            let per = bounded as f64 / cap as f64;
            print!(
                "STREAMPRICE {class} cap {cap}: bounded {bounded} rows ({per:.2} a capacity column, \
                 no dead-block zeroing);"
            );
            for n in ns {
                let native = price(cap, Some(n));
                print!(
                    " C {n}: native {native} (+{} = {:.2} a column short of the cap)",
                    bounded - native,
                    (bounded - native) as f64 / ((cap - n).max(1)) as f64
                );
            }
            println!();
        }
    }

    /// ★ D-ROUTE2-OPENINGS piece 8c at real sizes, against the HOST transcript
    /// (`DefaultTranscript<_, Blake3StdTranscriptHash>`, the verifier's own): ONE program at the F
    /// cap (10,240 columns, 245,792 bytes) appends C = 2, 557, 2,167, 7,697 and 10,240 columns
    /// (up to about 185 KB live and the cap) and its draw and the next one equal the host's.
    #[test]
    fn a_stream_absorb_at_real_lengths_is_the_host_transcript() {
        use crypto::fiat_shamir::default_transcript::DefaultTranscript;
        use crypto::fiat_shamir::is_transcript::IsTranscript;
        use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
        type Host =
            DefaultTranscript<crate::tables::types::GoldilocksExtension, Blake3StdTranscriptHash>;
        const CAP: usize = 10_240;
        let blocks = stream_blocks(CAP);
        let mut b = builder();
        let arena = b.declare_arena((1 + CAP + blocks) as u32);
        let count = b.hint_felt(arena, 0);
        let stream: Vec<Ext> = (0..CAP)
            .map(|i| b.hint_word(arena, 1 + i as u32).as_ext())
            .collect();
        let _full: Vec<Felt> = (0..blocks)
            .map(|k| b.hint_felt(arena, (1 + CAP + k) as u32))
            .collect();
        let mut tr = prefix(&mut b);
        let gamma = emit_stream_absorb(&mut b, &mut tr, &stream, count, StreamMutation::Honest);
        let next = tr.sample_ext(&mut b);
        b.public(gamma.as_cell());
        b.public(next.as_cell());
        let program = compile(b.finish());
        for n in [2usize, 557, 2_167, 7_697, CAP] {
            let values: Vec<FEE> = (0..CAP as u64).map(|i| ext(7 * n as u64 + i)).collect();
            let mut host = Host::new(&[]);
            host.append_field_element(&ext(0xFEED));
            let _ = host.sample_field_element();
            for v in &values[..n] {
                host.append_field_element(v);
            }
            let want = [host.sample_field_element(), host.sample_field_element()];
            let f = final_block(n);
            let mut a = vec![base_word(FE::from(n as u64))];
            a.extend(values.iter().map(ext_word));
            a.extend((0..blocks).map(|k| base_word(FE::from(u64::from(k < f)))));
            let got = publics(&program, &a).unwrap_or_else(|e| panic!("n {n}: {e}"));
            assert_eq!(
                got,
                want,
                "n {n} ({} bytes): the host transcript",
                32 + 24 * n
            );
            println!("STREAMHOST n {n}: {} bytes, equal to the host", 32 + 24 * n);
        }
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod carried_tests {
    use super::successor_tests::{builder, ext, publics};
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::word::{LfmWord, base_word, ext_word};
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
    type Host =
        DefaultTranscript<crate::tables::types::GoldilocksExtension, Blake3StdTranscriptHash>;

    /// The host side: a post-squeeze entry (one extension, a draw: what `prefix` emits), the
    /// phase-C factor values (= the columns), the columns, then `γ`, `γ′`, an append and a draw.
    fn host(columns: &[FEE]) -> Vec<FEE> {
        let mut h = Host::new(&[]);
        h.append_field_element(&ext(0xFEED));
        let _ = h.sample_field_element();
        for v in columns {
            h.append_field_element(v);
        }
        for v in columns {
            h.append_field_element(v);
        }
        let gamma = h.sample_field_element();
        let gamma_p = h.sample_field_element();
        h.append_field_element(&gamma_p);
        vec![gamma, gamma_p, h.sample_field_element()]
    }

    /// Arena: count, the doubled stream (`2·nmax`), the block unary. Publishes `γ`, `γ′` and a
    /// draw after an append (the host's three).
    fn program(nmax: usize, mutation: CarriedMutation) -> LfmProgram {
        let blocks = stream_blocks(2 * nmax);
        let mut b = builder();
        let arena = b.declare_arena((1 + 2 * nmax + blocks) as u32);
        let mut at = 0u32;
        let felt = |b: &mut LfmBuilder, at: &mut u32| {
            *at += 1;
            b.hint_felt(arena, *at - 1)
        };
        let count = felt(&mut b, &mut at);
        let doubled: Vec<Ext> = (0..2 * nmax)
            .map(|_| {
                at += 1;
                b.hint_word(arena, at - 1).as_ext()
            })
            .collect();
        let _full: Vec<Felt> = (0..blocks).map(|_| felt(&mut b, &mut at)).collect();
        let mut tr = super::successor_tests::prefix(&mut b);
        let table = emit_stream_table(&mut b, &doubled);
        let gamma = emit_carried_absorb(&mut b, &mut tr, &table, count, mutation);
        let [gamma_p, next] = emit_checkpoints_beyond_gamma(&mut b, &mut tr);
        for e in [gamma, gamma_p, next] {
            b.public(e.as_cell());
        }
        compile(b.finish())
    }

    /// ★ The differential's checkpoints beyond `γ` (review R-ROUTE2-8C-R2 piece 10, admission
    /// condition 8) on one program: the carried absorb and the native absorb of the same columns
    /// from one entry; [`emit_checkpoints_beyond_gamma`] on each. Honest: `γ`, `γ′` and the draw
    /// after appending `γ′` equal on both sides and to the host's. With one extra draw on the
    /// carried side after `γ` (the leaf's `cursor` fault): `γ` still equal, both checkpoints
    /// differ (the checkpoints see what `γ` does not).
    #[test]
    fn the_checkpoints_beyond_gamma_see_the_squeeze_cursor() {
        const NMAX: usize = 16;
        let prog = |skew: bool| -> LfmProgram {
            let blocks = stream_blocks(2 * NMAX);
            let mut b = builder();
            let arena = b.declare_arena((1 + 2 * NMAX + blocks) as u32);
            let count = b.hint_felt(arena, 0);
            let doubled: Vec<Ext> = (0..2 * NMAX)
                .map(|k| b.hint_word(arena, (1 + k) as u32).as_ext())
                .collect();
            let mut tr = super::successor_tests::prefix(&mut b);
            let mut native = tr.clone();
            let table = emit_stream_table(&mut b, &doubled);
            let gamma =
                emit_carried_absorb(&mut b, &mut tr, &table, count, CarriedMutation::Honest);
            if skew {
                let _ = tr.sample_ext(&mut b);
            }
            let cp = emit_checkpoints_beyond_gamma(&mut b, &mut tr);
            // The native side: the C live values twice (C is the test's, 11).
            for v in doubled[..11].iter().chain(&doubled[..11]) {
                native.absorb_ext(&mut b, *v);
            }
            let gamma_n = native.sample_ext(&mut b);
            let cp_n = emit_checkpoints_beyond_gamma(&mut b, &mut native);
            for e in [gamma, gamma_n, cp[0], cp_n[0], cp[1], cp_n[1]] {
                b.public(e.as_cell());
            }
            compile(b.finish())
        };
        let values: Vec<FEE> = (0..NMAX as u64).map(|i| ext(0xC0 + i)).collect();
        let a = arena(NMAX, &values, 11, false);
        let want = host(&values[..11]);
        let honest = publics(&prog(false), &a).expect("honest executes");
        assert_eq!(
            honest,
            [want[0], want[0], want[1], want[1], want[2], want[2]],
            "the host"
        );
        let skewed = publics(&prog(true), &a).expect("skewed executes");
        assert_eq!(
            skewed[0], skewed[1],
            "gamma unchanged by a later extra draw"
        );
        assert_ne!(skewed[2], skewed[3], "gamma' sees the cursor");
        assert_ne!(
            skewed[4], skewed[5],
            "the next append's draw sees the cursor"
        );
    }

    /// Piece 9's page group for the carried -> prepared handoff: member order DECODE (width 7),
    /// `k0 - 1` members of width 4, four PAGE_W (width 6), one of width 3; prefix 5 for DECODE
    /// and each page.
    const HANDOFF_PAGES: usize = 4;
    const HANDOFF_PREFIX: usize = 5;
    fn handoff_members(k0: usize) -> Vec<usize> {
        let mut v = vec![7];
        v.extend(std::iter::repeat_n(4, k0 - 1));
        v.extend(std::iter::repeat_n(6, HANDOFF_PAGES));
        v.push(3);
        v
    }

    /// The host: the carried entry as [`host`] (seed, factor occurrence, column occurrence, `γ`,
    /// `γ′`), one more draw (the carried chain's last squeeze), then the prepared append on the
    /// SAME transcript: DECODE's prefix, each page's prefix in member order; `γ` (no `γ′`: the
    /// prepared roots carry no answers); an append and a draw.
    fn handoff_host(columns: &[FEE], k0: usize) -> Vec<FEE> {
        let m = handoff_members(k0);
        let offset = |i: usize| m[..i].iter().sum::<usize>();
        let mut h = Host::new(&[]);
        h.append_field_element(&ext(0xFEED));
        let _ = h.sample_field_element();
        for v in columns.iter().chain(columns) {
            h.append_field_element(v);
        }
        let gamma = h.sample_field_element();
        let gamma_p = h.sample_field_element();
        let _ = h.sample_field_element();
        let mut prepared: Vec<FEE> = columns[..HANDOFF_PREFIX].to_vec();
        for p in 0..HANDOFF_PAGES {
            let o = offset(k0 + p);
            prepared.extend_from_slice(&columns[o..o + HANDOFF_PREFIX]);
        }
        for v in &prepared {
            h.append_field_element(v);
        }
        let gamma_prep = h.sample_field_element();
        h.append_field_element(&ext(0xBEEF));
        vec![gamma, gamma_p, gamma_prep, h.sample_field_element()]
    }

    /// Arena: [`arena`]'s (count, doubled stream, block unary), then DECODE's and each page's
    /// (present, ord0). The carried absorb, `γ`, `γ′`, a draw; then [`emit_prepared_gather`] on
    /// the SAME stream table and the prepared append on the same fork (or a fresh one:
    /// `PreparedFreshFork`), its `γ`, an append and a draw.
    fn handoff_program(nmax: usize, fresh_fork: bool, mutation: PreparedMutation) -> LfmProgram {
        let blocks = stream_blocks(2 * nmax);
        let mut b = builder();
        let arena = b.declare_arena((1 + 2 * nmax + blocks + 2 + 2 * HANDOFF_PAGES) as u32);
        let mut at = 0u32;
        let felt = |b: &mut LfmBuilder, at: &mut u32| {
            *at += 1;
            b.hint_felt(arena, *at - 1)
        };
        let count = felt(&mut b, &mut at);
        let doubled: Vec<Ext> = (0..2 * nmax)
            .map(|_| {
                at += 1;
                b.hint_word(arena, at - 1).as_ext()
            })
            .collect();
        let _full: Vec<Felt> = (0..blocks).map(|_| felt(&mut b, &mut at)).collect();
        let mut cell = |b: &mut LfmBuilder| MemberOpenCells {
            present: felt(b, &mut at),
            ord0: felt(b, &mut at),
            pieces: Vec::new(),
        };
        let decode = cell(&mut b);
        let pages: Vec<MemberOpenCells> = (0..HANDOFF_PAGES).map(|_| cell(&mut b)).collect();
        let mut tr = super::successor_tests::prefix(&mut b);
        let table = emit_stream_table(&mut b, &doubled);
        let gamma = emit_carried_absorb(&mut b, &mut tr, &table, count, CarriedMutation::Honest);
        let gamma_p = tr.sample_ext(&mut b);
        let _ = tr.sample_ext(&mut b);
        let refs: Vec<&MemberOpenCells> = pages.iter().collect();
        let values = emit_prepared_gather(
            &mut b,
            &table,
            &decode,
            HANDOFF_PREFIX,
            &refs,
            HANDOFF_PREFIX,
            mutation,
        );
        let mut fresh = WhirTranscript::for_builder(&mut b);
        let fork = if fresh_fork { &mut fresh } else { &mut tr };
        for v in &values {
            fork.absorb_ext(&mut b, *v);
        }
        let gamma_prep = fork.sample_ext(&mut b);
        let x = b.ext_const(&ext(0xBEEF));
        fork.absorb_ext(&mut b, x);
        let next = fork.sample_ext(&mut b);
        for e in [gamma, gamma_p, gamma_prep, next] {
            b.public(e.as_cell());
        }
        compile(b.finish())
    }

    /// ★ Piece 9 gate (review R-ROUTE2-8C-R2): the carried -> prepared handoff on ONE fork. After
    /// the carried entry (`emit_carried_absorb`: seed, factor occurrence, column occurrence, `γ`,
    /// `γ′`) and the chain's last squeeze, the prepared append starts from that 32-byte
    /// post-squeeze state with the prefixes gathered from the SAME stream table the carried absorb
    /// hashed (DECODE at ordinal 0, the pages at their slots' ordinals, a data position k0 = 2, 3),
    /// in prepared layout order, and draws `γ` (no `γ′`): equal to the HOST transcript (`γ`, `γ′`,
    /// the prepared `γ`, a draw after an append). Mutants: `PreparedFreshFork` (the append on a
    /// fresh fork) leaves the carried draws and moves the prepared `γ`; `PagesReversed` moves it.
    #[test]
    fn the_carried_fork_feeds_the_prepared_append() {
        const NMAX: usize = 64;
        let honest = handoff_program(NMAX, false, PreparedMutation::Honest);
        let fresh = handoff_program(NMAX, true, PreparedMutation::Honest);
        let reversed = handoff_program(NMAX, false, PreparedMutation::PagesReversed);
        for k0 in [2usize, 3] {
            let m = handoff_members(k0);
            let c: usize = m.iter().sum();
            let values: Vec<FEE> = (0..NMAX as u64).map(|i| ext(7_000 + 31 * i)).collect();
            let want = handoff_host(&values[..c], k0);
            let mut a = arena(NMAX, &values, c, false);
            let offset = |i: usize| m[..i].iter().sum::<usize>();
            a.extend([base_word(FE::one()), base_word(FE::zero())]);
            for p in 0..HANDOFF_PAGES {
                a.push(base_word(FE::one()));
                a.push(base_word(FE::from(offset(k0 + p) as u64)));
            }
            let got = publics(&honest, &a).unwrap_or_else(|e| panic!("k0 {k0}: {e}"));
            assert_eq!(got, want, "k0 {k0} (C {c}): the host handoff");
            let f = publics(&fresh, &a).expect("PreparedFreshFork executes");
            assert_eq!(f[..2], want[..2], "the carried draws are unchanged");
            assert_ne!(f[2], want[2], "PreparedFreshFork moves the prepared gamma");
            let r = publics(&reversed, &a).expect("PagesReversed executes");
            assert_ne!(r[2], want[2], "PagesReversed moves the prepared gamma");
            println!(
                "HANDOFF k0 {k0} C {c}: equal to the host; fresh fork and reversed pages move gamma"
            );
        }
    }

    fn final_block(n: usize) -> usize {
        3 * (n / 8) + STREAM_FINAL_AT[n % 8] as usize
    }

    /// `C` live columns of `values` extended `C`-periodically over `[0, C + nmax)` (their second
    /// occurrence at `[C, 2C)`), junk past it when `junk` (else zeros), the block unary.
    fn arena(nmax: usize, values: &[FEE], c: usize, junk: bool) -> Vec<LfmWord> {
        let blocks = stream_blocks(2 * nmax);
        let f = final_block(2 * c);
        let mut out = vec![base_word(FE::from(c as u64))];
        for k in 0..2 * nmax {
            let v = if k < c + nmax {
                values[k % c]
            } else if junk {
                ext(0x5EED + k as u64)
            } else {
                FEE::zero()
            };
            out.push(ext_word(&v));
        }
        out.extend((0..blocks).map(|k| base_word(FE::from(u64::from(k < f)))));
        out
    }

    /// ★ Review R-ROUTE2-8C blocker: ONE program at capacity 64 appends `seed ‖ stream ‖ stream`
    /// (`32 + 48·C` bytes, C = 1..=64: across 1,024 bytes at 20 / 21 and 2,048 at 41 / 42 / 43,
    /// and every even residue of `2·C` mod 8) and its `γ`, `γ′` and a draw after an append equal
    /// the HOST transcript's (`DefaultTranscript<_, Blake3StdTranscriptHash>`) appending the factor
    /// values and then the columns; junk past `C + nmax` changes nothing. Refused: a changed second
    /// occurrence (its first and last value), a changed periodic cell past `2·C`, cap + 1, count 0
    /// (the block unary all zero: only the lower bound refuses). Mutants: `SingleCopy` (=
    /// `DropPendingFactors` here) and `ExtraSqueeze` move `γ` on a successful execution;
    /// `NoCopyCheck` executes a forged second occurrence and moves `γ`.
    #[test]
    fn a_carried_absorb_is_the_host_transcript() {
        const NMAX: usize = 64;
        let honest = program(NMAX, CarriedMutation::Honest);
        let single = program(NMAX, CarriedMutation::SingleCopy);
        let squeeze = program(NMAX, CarriedMutation::ExtraSqueeze);
        let no_copy = program(NMAX, CarriedMutation::NoCopyCheck);
        let (mut single_moved, mut squeeze_moved) = (false, false);
        for c in 1..=NMAX {
            let values: Vec<FEE> = (0..NMAX as u64)
                .map(|i| ext(1_000 * c as u64 + i))
                .collect();
            let want = host(&values[..c]);
            let a = arena(NMAX, &values, c, false);
            let got = publics(&honest, &a).unwrap_or_else(|e| panic!("C {c}: {e}"));
            assert_eq!(got, want, "C {c} ({} bytes): the host", 32 + 48 * c);
            let junk = arena(NMAX, &values, c, true);
            assert_eq!(
                publics(&honest, &junk).unwrap(),
                want,
                "C {c}: junk past C + nmax"
            );
            single_moved |= publics(&single, &a).is_ok_and(|x| x != want);
            squeeze_moved |= publics(&squeeze, &a).is_ok_and(|x| x != want);
            // A changed second occurrence: its first value and its last.
            for k in [c, 2 * c - 1] {
                let mut bad = a.clone();
                bad[1 + k] = ext_word(&ext(0xBAD));
                assert!(
                    publics(&honest, &bad).is_err(),
                    "C {c}: second occurrence at {k}"
                );
                let moved = publics(&no_copy, &bad).expect("NoCopyCheck executes");
                assert_ne!(
                    moved, want,
                    "C {c}: NoCopyCheck hashes the forged occurrence"
                );
            }
            // A periodic cell past 2C (read by the check only) changed.
            if 2 * c < c + NMAX {
                let mut bad = a.clone();
                bad[1 + 2 * c] = ext_word(&ext(0xBAD));
                assert!(publics(&honest, &bad).is_err(), "C {c}: periodic cell");
            }
            if [20, 21, 41, 42, 43].contains(&c) {
                println!("CARRIED C {c}: {} bytes, equal to the host", 32 + 48 * c);
            }
        }
        assert!(single_moved, "SingleCopy is load-bearing");
        assert!(squeeze_moved, "ExtraSqueeze is load-bearing");
        // cap + 1 (the count past the capacity) and count 0 under an all-zero block unary.
        let values: Vec<FEE> = (0..NMAX as u64).map(ext).collect();
        let mut a = arena(NMAX, &values, NMAX, false);
        a[0] = base_word(FE::from(NMAX as u64 + 1));
        assert!(publics(&honest, &a).is_err(), "cap + 1 refused");
        let mut a = arena(NMAX, &values, 1, false);
        a[0] = base_word(FE::zero());
        let blocks = stream_blocks(2 * NMAX);
        for k in 0..blocks {
            a[1 + 2 * NMAX + k] = base_word(FE::zero());
        }
        assert!(publics(&honest, &a).is_err(), "count 0 refused");
        println!(
            "CARRIED program {} instructions (NMAX {NMAX})",
            honest.instrs.len()
        );
    }

    /// ★ The carried absorb at the F cap (10,240 columns: 491,552 bytes at the cap) against the
    /// HOST transcript at C = 10 (the census minimum), 2,167 (median), 7,697 (maximum) and the
    /// cap; and its rows per capacity column (lean rounds at 8 a compression) against the native
    /// absorb of the two occurrences at those C.
    #[test]
    fn a_carried_absorb_at_real_lengths_is_the_host_transcript() {
        const CAP: usize = 10_240;
        let program = program(CAP, CarriedMutation::Honest);
        for c in [10usize, 2_167, 7_697, CAP] {
            let values: Vec<FEE> = (0..CAP as u64).map(|i| ext(3 * c as u64 + i)).collect();
            let want = host(&values[..c]);
            let got = publics(&program, &arena(CAP, &values, c, false))
                .unwrap_or_else(|e| panic!("C {c}: {e}"));
            assert_eq!(got, want, "C {c}: the host");
            println!(
                "CARRIEDHOST C {c}: {} bytes, equal to the host",
                32 + 48 * c
            );
        }
    }

    /// Rows of the carried absorb at a capacity (with the dead-block zeroing, as built) and of
    /// the native absorb of `2·C` values and the draw.
    fn price(cap: usize, native: Option<usize>) -> usize {
        let blocks = stream_blocks(2 * cap);
        let mut b = builder();
        let arena = b.declare_arena((1 + 2 * cap + blocks) as u32);
        let count = b.hint_felt(arena, 0);
        let doubled: Vec<Ext> = (0..2 * cap)
            .map(|k| b.hint_word(arena, (1 + k) as u32).as_ext())
            .collect();
        let _full: Vec<Felt> = (0..blocks)
            .map(|k| b.hint_felt(arena, (1 + 2 * cap + k) as u32))
            .collect();
        let mut tr = super::successor_tests::prefix(&mut b);
        let from = b.instrs().len();
        match native {
            None => {
                let table = emit_stream_table(&mut b, &doubled);
                let _ =
                    emit_carried_absorb(&mut b, &mut tr, &table, count, CarriedMutation::Honest);
            }
            Some(n) => {
                for v in doubled[..n].iter().chain(&doubled[..n]) {
                    tr.absorb_ext(&mut b, *v);
                }
                let _ = tr.sample_ext(&mut b);
            }
        }
        super::successor_tests::rows(&b, from)
    }

    /// What a capacity column of the carried absorb costs, by part and by chip (lean rounds at 8 a
    /// compression): the periodic-copy check (table, reads, asserts), the stream absorb over the
    /// doubled stream with and without the dead-block zeroing; at the F cap.
    #[test]
    fn the_carried_absorb_rows_by_part() {
        use crate::lfm::compiler::{NUM_CHIPS, chip, chip_rows_of};
        const CAP: usize = 10_240;
        let names = [
            "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
            "CAP", "CAP_READ",
        ];
        let part = |which: u8| -> [usize; NUM_CHIPS] {
            let blocks = stream_blocks(2 * CAP);
            let mut b = builder();
            let arena = b.declare_arena((1 + 2 * CAP + blocks) as u32);
            let count = b.hint_felt(arena, 0);
            let doubled: Vec<Ext> = (0..2 * CAP)
                .map(|k| b.hint_word(arena, (1 + k) as u32).as_ext())
                .collect();
            let _full: Vec<Felt> = (0..blocks)
                .map(|k| b.hint_felt(arena, (1 + 2 * CAP + k) as u32))
                .collect();
            let mut tr = super::successor_tests::prefix(&mut b);
            // The table is the copy check's (consumers share it): counted with it.
            let early = (which != 2).then(|| emit_stream_table(&mut b, &doubled));
            let from = b.instrs().len();
            let table = early.unwrap_or_else(|| emit_stream_table(&mut b, &doubled));
            match which {
                0 => {
                    let _ = emit_carried_absorb(
                        &mut b,
                        &mut tr,
                        &table,
                        count,
                        CarriedMutation::NoCopyCheck,
                    );
                }
                1 => {
                    let twice = b.add(count, count);
                    let _ = emit_stream_absorb(
                        &mut b,
                        &mut tr,
                        &doubled,
                        twice,
                        StreamMutation::Honest,
                    );
                }
                _ => {
                    let _ = emit_carried_absorb(
                        &mut b,
                        &mut tr,
                        &table,
                        count,
                        CarriedMutation::Honest,
                    );
                }
            }
            let mut r = [0usize; NUM_CHIPS];
            for i in &b.instrs()[from..] {
                let (c, n) = chip_rows_of(i);
                r[c] += n;
            }
            r[chip::B3L] *= 8;
            r
        };
        let (absorb, lean, all) = (part(0), part(1), part(2));
        let per = |r: &[usize; NUM_CHIPS]| -> String {
            names
                .iter()
                .zip(r)
                .filter(|x| *x.1 > 0)
                .map(|(n, &v)| format!("{n} {:.2}", v as f64 / CAP as f64))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let diff = |a: &[usize; NUM_CHIPS], b: &[usize; NUM_CHIPS]| -> [usize; NUM_CHIPS] {
            core::array::from_fn(|i| a[i] - b[i])
        };
        let total = |r: &[usize; NUM_CHIPS]| r.iter().sum::<usize>() as f64 / CAP as f64;
        println!(
            "CARRIEDPART all {:.2} a capacity column: {}",
            total(&all),
            per(&all)
        );
        let copy = diff(&all, &absorb);
        println!("CARRIEDPART copy check {:.2}: {}", total(&copy), per(&copy));
        println!(
            "CARRIEDPART stream absorb at 2C (zeroing on) {:.2}: {}",
            total(&absorb),
            per(&absorb)
        );
        println!(
            "CARRIEDPART stream absorb at 2C, zeroing off {:.2}: {}",
            total(&lean),
            per(&lean)
        );
        let zeroing = diff(&absorb, &lean);
        println!(
            "CARRIEDPART dead-block zeroing {:.2}: {}",
            total(&zeroing),
            per(&zeroing)
        );
    }

    /// The corrected carried absorb's price at the census's capacities (F 10,240, P 595, W 340)
    /// against the native absorb of both occurrences at the 51 statements' column counts.
    #[test]
    fn the_carried_absorb_price() {
        for (class, cap, ns) in [
            ('F', 10_240usize, vec![10usize, 2_167, 2_198, 7_697]),
            ('P', 595, vec![527, 557, 579]),
            ('W', 340, vec![215, 218, 231]),
        ] {
            let bounded = price(cap, None);
            let mut line = format!(
                "CARRIEDPRICE {class} cap {cap}: bounded {bounded} rows ({:.2} a capacity column);",
                bounded as f64 / cap as f64
            );
            for n in ns {
                let native = price(cap, Some(n));
                line += &format!(
                    " C {n}: native {native} ({:.2} a live column), +{}",
                    native as f64 / n as f64,
                    bounded - native
                );
            }
            println!("{line}");
        }
        // Review R-ROUTE2-LASTK M1: the last K's cap 7,407 (every r = 1..5) against D8's 5,927.
        let (at_5927, at_7407) = (price(5_927, None), price(7_407, None));
        println!(
            "CARRIEDPRICE last K: cap 5,927 {at_5927} rows, cap 7,407 {at_7407} rows: +{} rows \
             ({:.2} a capacity column)",
            at_7407 - at_5927,
            (at_7407 - at_5927) as f64 / 1_480.0
        );
    }
    /// D8 (amended by review R-ROUTE2-LASTK M1): the replacing mode's selection. F, W and P at their
    /// class caps; the LAST K (by position) at a full K's columns 5 x 1,480 + 7 = 7,407 for every
    /// r = 1..5; a K group before it (a full K), C and E keep the native absorb (`None`).
    #[test]
    fn d8_replaces_only_the_data_count_classes() {
        assert_eq!(replace_cap('F', false, &[3, 4], 10_240), Some(10_240));
        assert_eq!(replace_cap('F', false, &[3, 4], 334), Some(334));
        assert_eq!(replace_cap('W', false, &[3; 9], 0), Some(340));
        assert_eq!(replace_cap('P', false, &[6; 4], 0), column_cap('P'));
        for r in 1..=5usize {
            let cols: Vec<usize> = std::iter::repeat_n(1_480, r).chain([7]).collect();
            assert_eq!(
                replace_cap('K', true, &cols, 0),
                Some(7_407),
                "the last K, r = {r}"
            );
            assert_eq!(
                replace_cap('K', false, &cols, 0),
                None,
                "a K before the last"
            );
        }
        assert_eq!(replace_cap('C', false, &[50; 8], 0), None);
        assert_eq!(replace_cap('E', false, &[50; 4], 0), None);
        assert_eq!(replace_cap('?', false, &[1, 2], 0), None);
    }

    /// Review R-ROUTE2-LASTK M1: the carried caps and the routed groups pick the SAME last K, by
    /// position, at every r = 1..5 (two rules disagreed at r = 5 before: a full last K was routed
    /// but kept the native absorb), and no full K is either.
    #[test]
    fn the_carried_and_routed_last_k_agree_at_every_count() {
        let tuple = "KKCFP";
        let classes: Vec<Option<char>> = tuple.chars().map(Some).collect();
        let full_k: Vec<usize> = std::iter::repeat_n(1_480, 5).chain([7]).collect();
        let routed: Vec<usize> = super::super::route2_routing::routed_groups(
            tuple,
            super::super::route2_routing::route_caps,
        )
        .expect("routed groups")
        .into_iter()
        .filter(|x| x.1 == 'K')
        .map(|x| x.0)
        .collect();
        assert_eq!(routed, vec![1], "the last K alone is routed");
        for r in 1..=5usize {
            let last: Vec<usize> = std::iter::repeat_n(1_480, r).chain([7]).collect();
            let cols = vec![full_k.clone(), last, vec![42; 6], vec![10, 20], vec![6; 4]];
            let caps = carried_caps(&classes, &cols).expect("admitted");
            let carried_k: Vec<usize> = (0..classes.len())
                .filter(|&g| classes[g] == Some('K') && caps[g].is_some())
                .collect();
            assert_eq!(
                carried_k, routed,
                "r = {r}: the carried last K is the routed one"
            );
            assert_eq!(caps[1], Some(7_407), "r = {r}");
        }
    }

    /// KEY_VERSION 4: W opens at a variable shape like F (a short walk group's stack has fewer than
    /// four polynomials), so every W group carries an opening record; full K, C and E stay pinned.
    #[test]
    fn a_w_group_opens_at_a_variable_shape() {
        assert_eq!(opening_envelope('W', false), Some((21..=27, 1..=4)));
        assert_eq!(opening_envelope('F', false), Some((15..=27, 1..=4)));
        assert!(is_variable_class('W', false));
        for c in ['C', 'E'] {
            assert_eq!(opening_envelope(c, false), Some((27..=27, 4..=4)));
            assert!(!is_variable_class(c, false));
        }
        let groups: Vec<(usize, char)> = opening_groups("KKCWWEFP")
            .into_iter()
            .map(|(g, c, _, _)| (g, c))
            .collect();
        assert_eq!(
            groups,
            vec![(1, 'K'), (3, 'W'), (4, 'W'), (6, 'F'), (7, 'P')]
        );
    }

    /// The synthetic F group fits the common F column cap. A W group over 340 is refused by name.
    #[test]
    fn a_statement_over_an_entrys_column_caps_is_refused_by_name() {
        assert_eq!(tight_f_column_cap(4, 0), 4_007);
        assert_eq!(tight_f_column_cap(3, 1), 9_622);
        assert_eq!(tight_f_column_cap(6, 5), 2_588);
        assert_eq!(tight_f_column_cap(9, 8), 1_944);
        assert_eq!(tight_f_column_cap(10, 9), 10_240);
        assert_eq!(tight_f_column_cap(2, 20), 10_240);
        let classes = [
            Some('K'),
            Some('C'),
            Some('F'),
            Some('F'),
            Some('F'),
            Some('F'),
            Some('P'),
        ];
        let cols = vec![
            vec![1_480; 5].into_iter().chain([7]).collect::<Vec<_>>(),
            vec![252],
            vec![2_100, 2_000],
            vec![3_000],
            vec![2_000],
            vec![1_000],
            vec![563],
        ];
        let rect = carried_caps(&classes, &cols).expect("the default entry admits it");
        // The tuple's only K group is its LAST K (by position, R-ROUTE2-LASTK M1): carried at
        // 7,407 even with all five senders.
        assert_eq!(
            rect,
            vec![
                Some(7_407),
                None,
                Some(10_240),
                Some(10_240),
                Some(10_240),
                Some(10_240),
                column_cap('P')
            ]
        );
        let mut wide = cols;
        wide[6] = vec![341];
        let classes_w = [
            classes[0],
            classes[1],
            classes[2],
            classes[3],
            classes[4],
            classes[5],
            Some('W'),
        ];
        let err = carried_caps(&classes_w, &wide).expect_err("a W group over 340");
        assert!(err.contains("group 6 class W has 341 columns"), "{err}");
    }

    /// Review R-ROUTE2-REPLACE M1 (8k item 1): proof-level negatives of the cap reads the
    /// replacing mode's `γ` rests on, on a W-LFM proof of the carried absorb (stream table tag 0,
    /// the stream absorb's `cv_table` tag 1 and `block_table` tag 2). Each forgery executes (the
    /// executor answers one read as the forger chooses, [`crate::lfm::executor::test_cap_answer`],
    /// so everything downstream runs on the forged word) and moves `γ` off the host's; the
    /// prover proves it and `verify_wlfm` refuses it.
    mod cap_proof {
        use super::*;
        use crate::lfm::b3l_tables::test_cap;
        use crate::lfm::executor::test_cap_answer::{self, Forged};
        use crate::lfm::executor::{LfmExecution, Schedule, execute_scheduled};
        use crate::lfm::hash::HasherKind;
        use crate::lfm::instr::Instr;
        use crate::lfm::proof::{LfmFilled, lfm_fill_executed_under};
        use crate::lfm::wlfm::{
            WlfmBuild, WlfmProof, WlfmRate, build_wlfm, prove_wlfm_traces, test_format, verify_wlfm,
        };
        use crate::lfm::word::word_as_ext;

        /// `2·NMAX` stream rows and the stream absorb's tables leave the cap chunk padding rows.
        const NMAX: usize = 5;
        const C: usize = 3;
        /// The second-occurrence cell `C + J = NMAX` no other copy check reads.
        const J: usize = NMAX - C;
        const HASHER: HasherKind = HasherKind::Poseidon1W16;

        /// [`program`]'s carried absorb, with (`member`) one slot read of the stream table at
        /// ordinal 0 (`emit_member_columns`, width 1, present) before it, published first.
        fn cap_program(member: bool) -> LfmProgram {
            let blocks = stream_blocks(2 * NMAX);
            let mut b = builder();
            let arena = b.declare_arena((1 + 2 * NMAX + blocks) as u32);
            let count = b.hint_felt(arena, 0);
            let doubled: Vec<Ext> = (0..2 * NMAX)
                .map(|k| b.hint_word(arena, (1 + k) as u32).as_ext())
                .collect();
            let _full: Vec<Felt> = (0..blocks)
                .map(|k| b.hint_felt(arena, (1 + 2 * NMAX + k) as u32))
                .collect();
            let mut tr = super::super::successor_tests::prefix(&mut b);
            let table = emit_stream_table(&mut b, &doubled);
            if member {
                let one = b.felt_const(FE::one());
                let zero = b.felt_const(FE::zero());
                let v = emit_member_columns(&mut b, &table, one, zero, 1);
                b.public(v[0].as_cell());
            }
            let gamma =
                emit_carried_absorb(&mut b, &mut tr, &table, count, CarriedMutation::Honest);
            let gamma_p = tr.sample_ext(&mut b);
            let x = b.ext_const(&ext(0xBEEF));
            tr.absorb_ext(&mut b, x);
            let next = tr.sample_ext(&mut b);
            for e in [gamma, gamma_p, next] {
                b.public(e.as_cell());
            }
            compile(b.finish())
        }

        fn values() -> Vec<FEE> {
            (0..NMAX as u64).map(|i| ext(4_000 + i)).collect()
        }

        /// The program's cap reads in program order: `(tag, out cell)`.
        fn reads(p: &LfmProgram) -> Vec<(u32, u64)> {
            let mut tags = std::collections::HashMap::new();
            let mut out = Vec::new();
            for i in &p.instrs {
                match i {
                    Instr::CapTable(t) => {
                        tags.insert(t.handle.0, t.tag);
                    }
                    Instr::CapRead { handle, out: o, .. } => out.push((tags[&handle.0], o.0)),
                    _ => {}
                }
            }
            out
        }

        /// The program's cap tables' sizes, in tag order.
        fn table_sizes(p: &LfmProgram) -> Vec<usize> {
            p.instrs
                .iter()
                .filter_map(|i| match i {
                    Instr::CapTable(t) => Some(t.nodes.len()),
                    _ => None,
                })
                .collect()
        }

        fn run(
            p: &LfmProgram,
            a: &[LfmWord],
            forged: Vec<(u64, Forged)>,
        ) -> Result<LfmExecution, String> {
            let _answer = test_cap_answer::set(forged);
            execute_scheduled(p, &[a.to_vec()], Schedule::Serial).map_err(|e| format!("{e:?}"))
        }

        fn gamma(exec: &LfmExecution, member: bool) -> FEE {
            word_as_ext(&exec.public_words[usize::from(member)].1).expect("ext")
        }

        fn build(p: &LfmProgram) -> WlfmBuild {
            build_wlfm(p, HASHER, WlfmRate::Two).unwrap_or_else(|e| panic!("the W-LFM build: {e}"))
        }

        fn proved(build: &WlfmBuild, filled: LfmFilled) -> bool {
            let proof: WlfmProof = prove_wlfm_traces(build, filled, true)
                .expect("the prover does not check the lookup");
            verify_wlfm(&build.artifacts, &proof, &proof.public_words).is_ok()
        }

        fn verifies(build: &WlfmBuild, p: &LfmProgram, exec: LfmExecution) -> bool {
            proved(build, lfm_fill_executed_under(p, exec, HASHER, 0.0))
        }

        /// The honest table words, in tag order.
        fn words(exec: &LfmExecution, sizes: &[usize]) -> Vec<Vec<LfmWord>> {
            let mut at = 0;
            sizes
                .iter()
                .map(|&n| {
                    at += n;
                    exec.records.cap[at - n..at].to_vec()
                })
                .collect()
        }

        fn answer(word: LfmWord) -> Forged {
            Forged {
                tag: None,
                index: None,
                word,
            }
        }

        /// ★ M1: the honest carried absorb proves and verifies (`γ` the host's); then, each
        /// executing with `γ` moved and each refused by `verify_wlfm`:
        /// - the STREAM table: a second-occurrence cell changed and its copy-check read answered
        ///   with the periodic word (a stale node word: the word the cell would hold);
        /// - the same lie moved into the table (an LfmMem substitution of the stream cell: the
        ///   table row offers the periodic word, the read balances, the node's cell holds the
        ///   changed value);
        /// - `cv_table`: the final chaining value's first word answered with another node's;
        /// - `block_table`: the final block's first word answered with the next block's;
        /// - a wrong handle: the `cv_table` read answered as `block_table`'s row at the same
        ///   index, tag and word (a tuple the lookup holds).
        #[test]
        fn the_carried_absorbs_cap_reads_are_refused_when_forged() {
            let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
            let _fast = test_format::set(Some(2));
            let p = cap_program(false);
            let build = build(&p);
            let v = values();
            let want = host(&v[..C]);
            let a = arena(NMAX, &v, C, false);
            let honest = run(&p, &a, vec![]).expect("executes");
            assert_eq!(gamma(&honest, false), want[0], "the host's gamma");
            let sizes = table_sizes(&p);
            assert_eq!(sizes[0], 2 * NMAX, "the stream table first");
            assert_eq!(sizes.len(), 3, "stream, cv, block");
            let tables = words(&honest, &sizes);
            let rd = reads(&p);
            let by_tag =
                |t: u32| -> Vec<u64> { rd.iter().filter(|r| r.0 == t).map(|r| r.1).collect() };
            let (copy, cv, blk) = (by_tag(0), by_tag(1), by_tag(2));
            assert_eq!((copy.len(), cv.len(), blk.len()), (NMAX, 2, 4));
            assert!(verifies(&build, &p, honest), "the honest proof verifies");

            // The stream table: cell C + J changed (a second-occurrence cell no other check
            // reads); the copy check (cell C + J against cell J) refuses it.
            let mut bad = a.clone();
            bad[1 + C + J] = ext_word(&ext(0xBAD));
            assert!(run(&p, &bad, vec![]).is_err(), "the copy check refuses");
            let periodic = ext_word(&v[J]);
            let stale =
                run(&p, &bad, vec![(copy[J], answer(periodic))]).expect("the forgery executes");
            assert_ne!(gamma(&stale, false), want[0], "gamma moved");
            assert!(
                !verifies(&build, &p, stale),
                "STREAM stale node word refused"
            );

            // The same lie in the table row: the lookup balances, the node read refuses.
            let mut subst =
                run(&p, &bad, vec![(copy[J], answer(periodic))]).expect("the forgery executes");
            subst.records.cap[C + J] = periodic;
            assert!(
                !verifies(&build, &p, subst),
                "STREAM LfmMem substitution refused"
            );

            // cv_table: the read at 2f answered with the node before it.
            let honest = run(&p, &a, vec![]).expect("executes");
            let f2 =
                usize::try_from(honest.records.cap_read[NMAX].index.canonical()).expect("index");
            assert_eq!(
                tables[1][f2], honest.records.cap_read[NMAX].out,
                "the cv read's row"
            );
            let other = tables[1][if f2 > 0 { f2 - 1 } else { f2 + 2 }];
            assert_ne!(other, tables[1][f2]);
            let forged = run(&p, &a, vec![(cv[0], answer(other))]).expect("the forgery executes");
            assert_ne!(gamma(&forged, false), want[0], "gamma moved");
            assert!(!verifies(&build, &p, forged), "CV wrong node refused");

            // block_table: the read at 4f answered with block f + 1's (or f − 1's) first word.
            let r4 = honest.records.cap_read[NMAX + 2].index;
            let i4 = usize::try_from(r4.canonical()).expect("index");
            let j = if i4 + 4 < tables[2].len() {
                i4 + 4
            } else {
                i4 - 4
            };
            assert_ne!(tables[2][j], tables[2][i4]);
            let forged = run(&p, &a, vec![(blk[0], answer(tables[2][j]))]).expect("executes");
            assert_ne!(gamma(&forged, false), want[0], "gamma moved");
            assert!(!verifies(&build, &p, forged), "BLOCK wrong block refused");

            // A wrong handle: the cv read at 2f answered as block_table's (2, 2f, word) row.
            let w = tables[2][f2];
            assert_ne!(w, tables[1][f2]);
            let forged = run(
                &p,
                &a,
                vec![(
                    cv[0],
                    Forged {
                        tag: Some(FE::from(2u64)),
                        index: None,
                        word: w,
                    },
                )],
            )
            .expect("executes");
            assert_ne!(gamma(&forged, false), want[0], "gamma moved");
            assert!(!verifies(&build, &p, forged), "wrong handle refused");
        }

        /// ★ M1: a padding row's offer on the STREAM table. A slot read at ordinal 0 answered with
        /// a forged word (published), node 0's count dropped to match and the cap chunk's first
        /// padding row (tag 0, index 0) made to offer the forged word once: refused by the padding
        /// gate; with the gate dropped (the mutant, prover and verifier alike), the forgery is
        /// accepted, and `γ` is unmoved (the forged slot value is what a consumer would read).
        #[test]
        fn a_padding_rows_offer_on_the_stream_table_is_refused_and_its_gate_is_load_bearing() {
            let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
            use crate::lfm::chips::cap::cols;
            let _fast = test_format::set(Some(2));
            let p = cap_program(true);
            let v = values();
            let a = arena(NMAX, &v, C, false);
            let rd = reads(&p);
            assert_eq!(rd[0].0, 0, "the slot read is the stream table's");
            let forged = ext_word(&ext(0x777));
            let pad: usize = table_sizes(&p).iter().sum();
            let attempt = |drop: bool| {
                let _mutant = test_cap::set(test_cap::CapMutant {
                    drop_real_gate: drop,
                    ..Default::default()
                });
                let build = build(&p);
                let exec = run(&p, &a, vec![(rd[0].1, answer(forged))]).expect("executes");
                assert_eq!(exec.public_words[0].1, forged, "the forged slot value");
                let mut filled = lfm_fill_executed_under(&p, exec, HASHER, 0.0);
                let lean = filled.b3l_mut().expect("lean tables");
                let mut rows = Vec::new();
                for chunk in &mut lean.caps {
                    match chunk {
                        crate::lfm::b3l_tables::HeldTable::Wide(t) => rows.push(t),
                        _ => panic!("the cap chunk is held wide"),
                    }
                }
                let counts: Vec<usize> = rows.iter().map(|t| t.num_rows()).collect();
                let at = |row: usize| {
                    let mut start = 0usize;
                    for (k, &n) in counts.iter().enumerate() {
                        if row < start + n {
                            return (k, row - start);
                        }
                        start += n;
                    }
                    panic!("no cap chunk holds row {row}");
                };
                let (k, r) = at(0);
                assert_eq!(
                    *rows[k].get_main(r, cols::M),
                    FE::one(),
                    "one read of node 0"
                );
                rows[k].set_main(r, cols::M, FE::zero());
                let (k, r) = at(pad);
                assert_eq!(
                    *rows[k].get_main(r, cols::IS_REAL),
                    FE::zero(),
                    "a padding row"
                );
                assert_eq!(*rows[k].get_main(r, cols::TAG), FE::zero());
                assert_eq!(*rows[k].get_main(r, cols::INDEX), FE::zero());
                rows[k].set_main(r, cols::M, FE::one());
                for (j, x) in forged.iter().enumerate() {
                    rows[k].set_main(r, cols::W0 + j, *x);
                }
                proved(&build, filled)
            };
            assert!(!attempt(false), "the padding gate refuses the offer");
            assert!(
                attempt(true),
                "with the gate dropped the forgery is accepted"
            );
        }
    }
}

/// Review R-ROUTE2-CHAIN M3: [`super::merkle_cap::CapCells::select_live`] (the final site's cap
/// from the last live successor) under every cap lowering.
#[cfg(all(test, not(feature = "blake2b-320")))]
mod select_live_tests {
    use super::successor_tests::{Node, node, parent, words};
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::edsl::WrapDigest;
    use crate::lfm::executor::execute;
    use crate::lfm::merkle_cap::{CapCells, CapMux};
    use crate::lfm::whir_open::RootLanes;
    use crate::lfm::word::{LfmWord, base_word};

    /// A depth-4 tree over 16 leaves: its levels, leaf level first (cap at level 2).
    fn tree(seed: u64) -> Vec<Vec<Node>> {
        let mut levels = vec![(0..16).map(|i| node(seed + i)).collect::<Vec<Node>>()];
        while levels.last().unwrap().len() > 1 {
            let next = levels
                .last()
                .unwrap()
                .chunks(2)
                .map(|x| parent(&x[0], &x[1]))
                .collect();
            levels.push(next);
        }
        levels
    }

    /// Arena: cap A, cap B (4 nodes each), root A, root B, the bit, the leaf, two siblings, the
    /// index. `live` = A, `fallback` = B; the path verified on the selected cap.
    fn program(mode: CapMux) -> LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true)
            .with_cap_mux(mode);
        let arena = b.declare_arena(8 + 8 + 2 + 2 + 1 + 2 + 4 + 1);
        let digest = |b: &mut LfmBuilder, at: u32| {
            WrapDigest::from_pair(b.hint_word(arena, at), b.hint_word(arena, at + 1))
        };
        let cap_a: Vec<WrapDigest> = (0..4).map(|i| digest(&mut b, 2 * i)).collect();
        let cap_b: Vec<WrapDigest> = (0..4).map(|i| digest(&mut b, 8 + 2 * i)).collect();
        let root_a = digest(&mut b, 16);
        let root_b = digest(&mut b, 18);
        let bit = b.hint_felt(arena, 20);
        let leaf = digest(&mut b, 21);
        let siblings: Vec<WrapDigest> = (0..2).map(|i| digest(&mut b, 23 + 2 * i)).collect();
        let index = b.hint_felt(arena, 27);
        let bit = b.bit_dec(bit, 1)[0];
        let bits = b.bit_dec(index, 4);
        let ra = RootLanes::unpack(&mut b, root_a);
        let rb = RootLanes::unpack(&mut b, root_b);
        let live = CapCells::authenticate_at(&mut b, &cap_a, 2, ra.words());
        let fallback = CapCells::authenticate_at(&mut b, &cap_b, 2, rb.words());
        let selected = CapCells::select_live(&mut b, bit, &live, &fallback);
        selected.verify_path(&mut b, leaf, &bits, &siblings);
        compile(b.finish())
    }

    fn arena(
        a: &[Vec<Node>],
        bt: &[Vec<Node>],
        bit: u64,
        path_tree: &[Vec<Node>],
        i: usize,
    ) -> Vec<LfmWord> {
        let mut out = Vec::new();
        for n in a[2].iter().chain(&bt[2]) {
            out.extend(words(n));
        }
        out.extend(words(&a[4][0]));
        out.extend(words(&bt[4][0]));
        out.push(base_word(FE::from(bit)));
        out.extend(words(&path_tree[0][i]));
        out.extend(words(&path_tree[0][i ^ 1]));
        out.extend(words(&path_tree[1][(i >> 1) ^ 1]));
        out.push(base_word(FE::from(i as u64)));
        out
    }

    #[test]
    fn select_live_takes_the_selected_tree_and_refuses_the_other() {
        let (a, bt) = (tree(0xA000), tree(0xB000));
        for mode in [CapMux::Plain, CapMux::Packed, CapMux::Indexed] {
            let p = program(mode);
            for i in [0usize, 5, 10, 15] {
                let run = |bit: u64, t: &[Vec<Node>]| execute(&p, &[arena(&a, &bt, bit, t, i)]);
                assert!(
                    run(1, &a).is_ok(),
                    "{mode:?} leaf {i}: bit 1 opens the live tree"
                );
                assert!(
                    run(0, &bt).is_ok(),
                    "{mode:?} leaf {i}: bit 0 opens the fallback"
                );
                assert!(
                    run(1, &bt).is_err(),
                    "{mode:?} leaf {i}: bit 1 refuses the fallback"
                );
                assert!(
                    run(0, &a).is_err(),
                    "{mode:?} leaf {i}: bit 0 refuses the live tree"
                );
            }
        }
    }
}

/// Review R-ROUTE2-CHAIN M2's packer arms address live cells by [`chain_sites`]: its walk equals
/// `round_words` round by round at every admitted `(h, t)` of the default format, and every named
/// site lies inside the run's words.
#[cfg(all(test, not(feature = "blake2b-320")))]
mod chain_sites_tests {
    use super::*;

    #[test]
    fn chain_sites_walk_the_round_words_at_every_admitted_shape() {
        for h in 21..=27 {
            let cfg = crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)]);
            let base = super::super::whir_chain::ChainShape::for_hash(
                &cfg,
                h,
                crate::lfm::edsl::WrapHash::Blake3,
            );
            for t in 1..=4 {
                let shape = if t > 1 { base.run(t) } else { base.clone() };
                let sites = chain_sites(&shape);
                let total = super::super::whir_chain::RoundStorage::words(&shape) as usize;
                for k in [
                    Some(sites.r0_last_value),
                    Some(sites.r1_sibling),
                    sites.optional_root,
                    Some(sites.final_value),
                    sites.tail_message,
                    Some(sites.final_nonce),
                ]
                .into_iter()
                .flatten()
                {
                    assert!(
                        k < total,
                        "({h},{t}): a site inside the run's {total} words"
                    );
                }
                let rf = (0..shape.rounds())
                    .find(|&r| shape.final_vars_at(r).is_some())
                    .unwrap();
                assert_eq!(sites.optional_root.is_some(), rf == 3, "({h},{t})");
            }
        }
    }
}

/// Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): the class envelopes' layouts at every
/// admitted `(h, t)`, without a proof (the placement is value-blind: [`envelope_layout`] traces
/// [`ChainWiresOwned::from_native_with`]'s cells back to their hints).
#[cfg(all(test, not(feature = "blake2b-320")))]
mod envelope_tests {
    use super::*;
    use crate::lfm::edsl::WrapHash;
    use crate::lfm::whir_chain::{ChainShape, RoundStorage};

    fn cfg() -> multilinear::whir_chain::ChainConfig {
        crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, 27)])
    }

    fn shape_at(h: usize) -> ChainShape {
        ChainShape::for_hash(&cfg(), h, WrapHash::Blake3)
    }

    /// Every admitted `(h, t)` of F, P and the last K
    /// packs at its class envelope: one dims list a class (so one arena length, `E`), every native
    /// word in exactly one live slot (refused otherwise), and the dead cells where the shape says:
    /// class (a) index messages `2·(2 − i)` and tail messages `2·(9 − v)` (both asserted), class
    /// (b) round-0 value blocks `Q0·64·(4 − t)`, final values `512 − 2^L`, the optional round
    /// all dead exactly where `h` has none. Prints `E`, the native `N = 1 + words(h, t)` and the
    /// dead counts by slot.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn every_admitted_shape_packs_at_its_class_envelope() {
        for (class, last_k) in [('F', false), ('P', false), ('K', true)] {
            let (hs, polys) = opening_envelope(class, last_k).expect("an envelope");
            let cases: Vec<(usize, ChainCase)> =
                hs.clone().map(|h| (h, chain_case(&cfg(), h, 1))).collect();
            let env = envelope_of(&shape_at, &cases, polys.clone()).expect("the envelope");
            let e = env.words();
            println!("R2ENV class {class}: E = {e} words");
            for (h, case) in &cases {
                for t in polys
                    .clone()
                    .filter(|&t| opening_allowed(class, last_k, *h, t))
                {
                    let run = run_shape_at(&shape_at(*h), t);
                    let l = envelope_layout(&run, &cases).expect("the layout");
                    assert_eq!(l.words(), e, "{class} ({h},{t}): one arena length a class");
                    assert_eq!(l.template.dims(), env.template.dims(), "{class} ({h},{t})");
                    let n = 1 + RoundStorage::words(&run) as usize;
                    let count = |d: DeadSlot| {
                        l.slots
                            .iter()
                            .filter(|s| matches!(s, EnvelopeSlot::Dead(x, _) if *x == d))
                            .count()
                    };
                    let live = l
                        .slots
                        .iter()
                        .filter(|s| matches!(s, EnvelopeSlot::Native(_)))
                        .count();
                    assert_eq!(live, n - 1, "{class} ({h},{t}): every native word once");
                    let i = case.index_vars.max(run.index_vars());
                    assert_eq!(count(DeadSlot::IndexMessage), 2 * (R0_INDEX_MESSAGES - i));
                    let (rf, fv) = case.final_at.expect("a final round");
                    let v: usize = case.schedule[rf + 1..].iter().sum();
                    assert_eq!(count(DeadSlot::TailMessage), 2 * (TAIL_SLOTS - v));
                    assert_eq!(
                        count(DeadSlot::R0Value),
                        case.queries[0] * R0_BLOCK * (R0_MAX_POLYS - t),
                        "{class} ({h},{t}): round 0's dead blocks"
                    );
                    assert_eq!(count(DeadSlot::FinalValue), FINAL_MAX_VALUES - (1 << fv));
                    let inert = case.site_round(Site::Optional).is_none();
                    assert_eq!(count(DeadSlot::Optional) > 0, inert, "{class} ({h},{t})");
                    assert_eq!(count(DeadSlot::First) > 0, rf == 1, "{class} ({h},{t})");
                    // Review R-ROUTE2-PACKER L3: the closed forms of the path and query slots
                    // (a digest is two words).
                    let dw = run.digest_words;
                    assert_eq!(
                        count(DeadSlot::R0Sibling),
                        dw * case.queries[0] * (R0_PATH_SLOTS - case.siblings(0)),
                        "{class} ({h},{t}): round 0's identity siblings"
                    );
                    let mut path = 0;
                    for site in [Site::First, Site::Optional] {
                        if let Some(r) = case.site_round(site) {
                            let (p, _) =
                                site_dims(&cases, |c| c.site_round(site)).expect("a live site");
                            path += dw * case.queries[r] * (p - case.siblings(r));
                        }
                    }
                    let (fp, fq) =
                        site_dims(&cases, |c| c.final_at.map(|(r, _)| r)).expect("the final site");
                    path += dw * case.queries[rf] * (fp - case.siblings(rf));
                    assert_eq!(
                        count(DeadSlot::SitePath),
                        path,
                        "{class} ({h},{t}): path slots"
                    );
                    assert_eq!(
                        count(DeadSlot::FinalQuery),
                        (fq - case.queries[rf]) * (16 + dw * fp),
                        "{class} ({h},{t}): final queries past the live Q"
                    );
                    let by: Vec<(DeadSlot, usize)> =
                        [DeadSlot::IndexMessage, DeadSlot::TailMessage]
                            .into_iter()
                            .chain(DeadSlot::FREE)
                            .map(|d| (d, count(d)))
                            .collect();
                    println!(
                        "R2ENV {class} ({h},{t}): N {n} E {e} delta {:+} dead {by:?}",
                        e as i64 - n as i64
                    );
                }
            }
        }
    }

    /// Review R-ROUTE2-PACKER L2: [`opening_groups`] (the descriptor's opening record) is the set
    /// of variable groups by the ONE predicate, and that predicate is D6's rule (every F and, since
    /// KEY_VERSION 4, every W, the P, the last K) over class strings with and without a K, several K, and a K that is not last.
    #[test]
    fn the_opening_groups_are_the_variable_groups() {
        for classes in ["KKFFP", "FFP", "KCFWEKFP", "KKKFFFFFFFP", "CEFP", "KFKFP"] {
            let last_k = crate::block_whir::slot_plan::last_k(classes);
            let by_rule: Vec<usize> = classes
                .chars()
                .enumerate()
                .filter(|&(g, c)| matches!(c, 'F' | 'W' | 'P') || (c == 'K' && Some(g) == last_k))
                .map(|(g, _)| g)
                .collect();
            let by_predicate: Vec<usize> = classes
                .chars()
                .enumerate()
                .filter(|&(g, c)| is_variable_class(c, Some(g) == last_k))
                .map(|(g, _)| g)
                .collect();
            let recorded: Vec<usize> = opening_groups(classes).iter().map(|x| x.0).collect();
            assert_eq!(by_predicate, by_rule, "{classes}");
            assert_eq!(recorded, by_rule, "{classes}");
        }
    }

    /// The leaf's hint and the packer's order are one: [`hint_envelope`] hints word `at + k` for
    /// canonical cell `k` (consecutive offsets, `at` advanced by `E`), and its dims are the
    /// template's.
    #[test]
    #[cfg_attr(
        feature = "test-security",
        ignore = "production posture: route 2's shapes (229 queries, R0_CAP)"
    )]
    fn the_envelope_hints_in_the_canonical_order() {
        let cases: Vec<(usize, ChainCase)> =
            (21..=27).map(|h| (h, chain_case(&cfg(), h, 1))).collect();
        let env = envelope_of(&shape_at, &cases, 1..=4).expect("the envelope");
        let mut b = LfmBuilder::new();
        let arena = b.declare_arena(1 << 20);
        let mut at = 7u32;
        let wires = hint_envelope(&mut b, arena, &mut at, &env);
        assert_eq!(at as usize, 7 + env.words());
        assert_eq!(wires.dims(), env.template.dims());
        let index: std::collections::HashMap<_, _> = b
            .instrs()
            .iter()
            .filter_map(|i| match i {
                super::super::instr::Instr::Hint { index, out, .. } => Some((*out, *index)),
                _ => None,
            })
            .collect();
        for (k, c) in wires.cells().iter().enumerate() {
            assert_eq!(index[&c.addr()], 7 + k as u32, "cell {k}");
        }
    }
}

/// Review R-ROUTE2-SLOTS H1: an ABSENT slot reads its columns at `ord0 + present·j` = cell 0, so a
/// KECCAK_RND-wide absent body (1,480 columns) over D7's tightest F streams (2·13 cells at
/// positions 6 and 7 of the KEY_VERSION 4 table) EXECUTES and reads zeros, while a
/// present slot beside it reads its own columns; the former `[0, W)` reads would index past these
/// tables (no execution) and the former emission assert panicked.
#[cfg(all(test, not(feature = "blake2b-320")))]
mod absent_read_tests {
    use super::*;
    use crate::lfm::compiler::compile;
    use crate::lfm::executor::execute;
    use crate::lfm::word::{base_word, ext_word, word_as_ext};

    #[test]
    fn an_absent_wide_slot_reads_cell_zero_at_the_tight_f_caps() {
        let wide = crate::tables::keccak_rnd::cols::NUM_COLUMNS;
        for (n_f, pos) in [(7usize, 6usize), (9, 7)] {
            let cap = tight_f_column_cap(n_f, pos);
            assert!(
                wide > 2 * cap,
                "the absent body is wider than the stream ({wide} vs {cap})"
            );
            let cells = 2 * cap;
            let present_w = cap.min(5);
            let mut b = successor_tests::builder();
            let a = b.declare_arena((cells + 1) as u32);
            let doubled: Vec<Ext> = (0..cells)
                .map(|k| b.hint_word(a, k as u32).as_ext())
                .collect();
            let ord0 = b.hint_felt(a, cells as u32);
            let table = emit_stream_table(&mut b, &doubled);
            let (one, zero) = (b.felt_const(FE::one()), b.felt_const(FE::zero()));
            let present = emit_member_columns(&mut b, &table, one, ord0, present_w);
            let absent = emit_member_columns(&mut b, &table, zero, zero, wide);
            for v in present.iter().chain(&absent) {
                b.public(v.as_cell());
            }
            let program = compile(b.finish());
            let val = |k: usize| {
                crate::tables::types::FEE::new([
                    FE::from(1000 + k as u64),
                    FE::from(7u64),
                    FE::from(k as u64),
                ])
            };
            let mut words: Vec<_> = (0..cells).map(|k| ext_word(&val(k))).collect();
            let at = cap - present_w;
            words.push(base_word(FE::from(at as u64)));
            let out = execute(&program, &[words]).expect("an absent wide slot executes");
            let got: Vec<_> = out
                .public_words
                .iter()
                .map(|(_, w)| word_as_ext(w).expect("ext"))
                .collect();
            assert_eq!(got.len(), present_w + wide);
            for j in 0..present_w {
                assert_eq!(got[j], val(at + j), "({n_f}, {pos}) present column {j}");
            }
            assert!(
                got[present_w..]
                    .iter()
                    .all(|v| *v == crate::tables::types::FEE::zero()),
                "({n_f}, {pos}) the absent slot reads zeros"
            );
        }
    }
}
