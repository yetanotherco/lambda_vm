//! W-LFM tables proving twelve-round RFC 7693 BLAKE2b on the `LfmMem` bus (PoC, piece 3 of the
//! 160-bit plan): `B2L_HEAD` and `B2L_ROUND`, beside the B3L tables of [`super::blake3_lean`].
//!
//! [`round`] is one of the twelve rounds a row (all eight Gs), 461 columns and 124 constraints of
//! degree 3, in even/odd bit planes (D-CHEAP-B2L): a 32-bit limb is `E + 2·O`, its even and odd
//! bits as base-four digits. An XOR is checked plane by plane as `X + Y − Z ∈ 2·S16` (each digit
//! of `X + Y` is `Z + 2W` uniquely), the rotations by 32, 24 and 16 are linear relabels of planes
//! stored split at the rotation, and ROTR63 is ROTL1 on planes (the odd plane's top digit stored
//! apart). The additions read halves rebuilt from the planes and keep the guest round's carry
//! equations. Every plane piece is a lookup into the [`spread`] table (`B2L_SPREAD`) at its digit
//! count, every residual a doubled lookup; the chain on [`ROUND_BUS`] carries the guest round's
//! tuple, so the head is unchanged. `MU`, `TAG`, `RND` and the ten-way one-hot `E` of the SIGMA
//! row are preprocessed: a program-derived schedule of exactly [`ROUNDS`] rows a compression.
//!
//! [`head`] is the native call row: the chaining value `h` (the parameter-block IV for an output of
//! [`HeadConstraints::outlen`] bytes under `IVF`, else read from memory), the 128-byte block (16
//! `u32`-pair lanes or 16 big-endian field elements), the counter folded into `v12` and the final
//! flag into `v14`, round 0 sent and round 12 received on the chain, and
//! `h' = h ⊕ v[0..8] ⊕ v[8..16]` by 128 XOR lookups. The final flag is preprocessed. The counter
//! is preprocessed too (`V12`, the immediate mode: the program fixes the length), or, under the
//! preprocessed `CTR` (the data-counter mode, for a stream whose length the program computes),
//! `t = base + DT` for the counter word `(base_lo, base_hi, 0, 0)` read at `CADDR` and the
//! preprocessed transition `DT < 2^32`: `t`'s bytes `TB` and `v12`'s bytes `VB = IV[4] ⊕ TB` are
//! byte XOR lookups, the word's read is `(t_lo + 2^32·CY − DT, t_hi − CY, 0, 0)` with `CY` the
//! carry bit, and `VB` is zero off `CTR` (so an immediate row's `v12` is its `V12`). For `T_lo`,
//! `T_hi < 2^32` and `CY` a bit, `T_lo + 2^32·CY ≡ x0 + DT` (below `2^33 < p`) fixes `CY` and
//! `T_lo` from the canonical `x0 + DT`, and `T_hi ≡ x1 + CY` fixes `T_hi`: one `t` a word.
//!
//! The head writes `h'` as four memory words of four `u32` lanes (a non-final block's chaining
//! value, a 32-byte digest's first two words), a tail word `(h'_lane8, h'_lane9, 0, 0)` that
//! completes a 40-byte digest (and is the 320 sponge's carried 8 bytes), and the first 32 digest
//! bytes reversed as two words (the transcript's `sample()`, free on the bus). Each 64-byte half of the block has its own mode
//! (lanes or felts), so a joint leaf's 64-byte prefix shares its first block with eight felts.
//!
//! Bounds: the message bytes are paired byte lookups; `h`'s bytes, the final state's bytes and the
//! feed-forward's bytes are XOR operands; the chain's halves are built from checked bytes (the head)
//! or from spread-checked planes (a round) on every sender, so a receiver's `a`, `c` and message
//! half columns are bounded by induction; its `b` and `d` planes are spread-checked where it reads
//! them. An XOR's three planes are each in `S16` (checked or built from checked pieces), and
//! `X + Y − Z = 2W` with `W ∈ S16` then pins `Z = X ⊕ Y` digit by digit: the digits of
//! `X + Y − Z` lie in `{−1, 0, 1, 2}`, a complete residue system mod 4, so the integer (far below
//! the field's order) has one such expansion.

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use executor::blake2::{IV, SIGMA};

use crate::tables::types::{BusId, FE, GoldilocksExtension, GoldilocksField};

use super::blake3_lean::{Lin, OP_PAIR, OP_XOR, XOR_BUS};

type F = GoldilocksField;
type E = GoldilocksExtension;

/// RFC 7693 BLAKE2b: twelve rounds.
pub const ROUNDS: usize = 12;

/// The round chain's bus: `(tag, round, round mod 10, v, m)` as halves.
pub const ROUND_BUS: u64 = BusId::B2lRound as u64;

/// Bytes of a block.
pub const BLOCK_BYTES: usize = 128;

// =========================================================================
// The round row
// =========================================================================

pub mod round {
    //! `B2L_ROUND` columns (461): the preprocessed `[MU, TAG, RND, E[10]]`, the incoming `a`
    //! and `c` lanes as `u32` halves, the incoming `b` and `d` lanes as even/odd bit planes, the
    //! message as halves, then eight Gs of [`G_WIDTH`] cells.
    //!
    //! A 32-bit limb `x` is held as two planes `x = E + 2·O`: `E = Σ 4^i·bit_{2i}(x)` and
    //! `O = Σ 4^i·bit_{2i+1}(x)`, each in `S16` (sixteen base-four digits that are 0 or 1). A
    //! word's planes are `[E_lo, O_lo, E_hi, O_hi]`.
    pub const MU: usize = 0;
    /// The compression's tag on the chain.
    pub const TAG: usize = 1;
    /// The round index within the compression.
    pub const RND: usize = 2;
    /// One-hot: the round index modulo 10.
    pub const E_: usize = 3;
    pub const PREP_WIDTH: usize = 13;
    /// `v0..3` as halves (lane `i` at `AI + 2i`).
    pub const AI: usize = 13;
    /// `v8..11` as halves.
    pub const CI: usize = 21;
    /// `v4..7` as planes (lane `4 + i` at `BP + 4i`).
    pub const BP: usize = 29;
    /// `v12..15` as planes.
    pub const DP: usize = 45;
    /// The message's 16 words as halves.
    pub const M: usize = 61;
    /// The first G's cells.
    pub const G0: usize = 93;
    /// Cells of a G.
    pub const G_WIDTH: usize = 46;

    // Offsets inside a G.
    /// `A1 = a + b + x`, planes.
    pub const A1: usize = 0;
    /// `C1 = c + d1`, planes.
    pub const C1: usize = 4;
    /// `A2 = A1 + b1 + y`, planes.
    pub const A2: usize = 8;
    /// `C2 = C1 + d2`, planes.
    pub const C2: usize = 12;
    /// `D1X = d ⊕ A1` (before `ROTR32`), planes.
    pub const D1X: usize = 16;
    /// `B1X = b ⊕ C1` (before `ROTR24`): per half `h` at `B1X + 4h`, the planes of its low 24
    /// bits (`S12` each) then of its top 8 (`S4` each).
    pub const B1X: usize = 20;
    /// `D2X = d1 ⊕ A2` (before `ROTR16`): per half `h` at `D2X + 4h`, the planes of its low 16
    /// bits then of its top 16 (`S8` each).
    pub const D2X: usize = 28;
    /// `ZX = b1 ⊕ C2` (before `ROTR63`): per half `h` its even plane at `ZX + 2h` (`S16`) and its
    /// odd plane's low fifteen digits at `ZX + 2h + 1` (`S15`); its top bit (bit 31) at
    /// `ZX + 4 + h`.
    pub const ZX: usize = 36;
    /// The three-addend sums' carries: `A1`'s two, `A2`'s two, each in `{0, 1, 2}`.
    pub const K: usize = 42;

    pub const NUM_COLUMNS: usize = G0 + 8 * G_WIDTH;
    pub const MAIN_COLUMNS: usize = NUM_COLUMNS - PREP_WIDTH;
    const _: () = assert!(NUM_COLUMNS == 461);
    /// `MU` and `E` (12) and fourteen a G.
    pub const NUM_CONSTRAINTS: usize = 124;
    /// 56 spread lookups a G, 32 incoming planes, the chain's two.
    pub const NUM_INTERACTIONS: usize = 482;

    /// The first cell of G number `g` (0..8).
    pub const fn g_base(g: usize) -> usize {
        G0 + G_WIDTH * g
    }
}

/// `B2L_ROUND`'s 124 constraints (degree 3).
#[derive(Clone, Copy, Debug, Default)]
pub struct RoundConstraints;

/// The spread bus: `(k, s)` with `s ∈ S_k` (`k` in 4, 8, 12, 15, 16), or `(`[`SPREAD_DBL`]`, 2s)`
/// with `s ∈ S16`; the [`spread`] table provides both.
pub const SPREAD_BUS: u64 = BusId::B2lSpread as u64;

/// The tag of a doubled spread lookup: `X + Y − Z ∈ 2·S16`, an XOR residual.
pub const SPREAD_DBL: i64 = 32;

/// `x`'s even bits (`ODD = 0`) or odd bits as base-four digits.
pub fn plane(x: u32, odd: u32) -> u64 {
    // Bit `2i + odd` lands at bit `2i`: one shift and a mask.
    u64::from((x >> odd) & 0x5555_5555)
}

/// An honest plane's digits back as bits: the inverse of [`plane`] on bits `2i + odd`.
fn compact(p: u64) -> usize {
    let mut x = p & 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF;
    x as usize
}

/// Bits `2i + odd` of `x`, packed: [`plane`]'s digits as an index.
fn bits_of(x: u32, odd: u32) -> usize {
    compact(plane(x, odd))
}

/// A word's planes `[E_lo, O_lo, E_hi, O_hi]` as linear forms.
type Planes = [Lin; 4];

fn planes_at(c: usize) -> Planes {
    core::array::from_fn(|k| Lin::col(c + k))
}

/// A word's two `u32` halves from its planes: `E + 2·O`.
fn halves_of(p: &Planes) -> [Lin; 2] {
    [
        p[0].clone().plus(&p[1].scaled(2)),
        p[2].clone().plus(&p[3].scaled(2)),
    ]
}

/// The planes of a word stored split at bit `low` of each half (`low` even): per half `h` at
/// `c + 4h`, `[E_low, O_low, E_top, O_top]`.
fn split_planes(c: usize, low: usize) -> Planes {
    let s = 1i64 << low; // 4^(low / 2)
    core::array::from_fn(|k| {
        let (h, odd) = (k / 2, k % 2);
        Lin::col(c + 4 * h + odd).plus(&Lin::col(c + 4 * h + 2 + odd).scaled(s))
    })
}

/// [`split_planes`]' word rotated right by `low` bits: half `h` is the top `32 − low` bits of
/// half `h` then the low `low` bits of half `1 − h`.
fn split_rotated(c: usize, low: usize) -> Planes {
    let s = 1i64 << (32 - low); // 4^((32 − low) / 2)
    core::array::from_fn(|k| {
        let (h, odd) = (k / 2, k % 2);
        Lin::col(c + 4 * h + 2 + odd).plus(&Lin::col(c + 4 * (1 - h) + odd).scaled(s))
    })
}

/// `ZX`'s planes at G base `base`.
fn zx_planes(base: usize) -> Planes {
    let z = base + round::ZX;
    core::array::from_fn(|k| {
        let (h, odd) = (k / 2, k % 2);
        if odd == 0 {
            Lin::col(z + 2 * h)
        } else {
            Lin::col(z + 2 * h + 1).plus(&Lin::col(z + 4 + h).scaled(1 << 30))
        }
    })
}

/// `b2 = ROTL1(ZX)`'s planes: the new odd plane of half `h` is `ZX`'s even plane, the new even
/// plane `4·low_h + top_{1−h}`.
fn b2_planes(base: usize) -> Planes {
    let z = base + round::ZX;
    core::array::from_fn(|k| {
        let (h, odd) = (k / 2, k % 2);
        if odd == 1 {
            Lin::col(z + 2 * h)
        } else {
            Lin::col(z + 2 * h + 1)
                .scaled(4)
                .plus(&Lin::col(z + 4 + (1 - h)))
        }
    })
}

/// One G's wiring: its inputs, its stored words and its outputs, as linear forms.
struct GWires {
    a: [Lin; 2],
    b: Planes,
    c: [Lin; 2],
    d: Planes,
    a1: Planes,
    c1: Planes,
    a2: Planes,
    c2: Planes,
    d1x: Planes,
    d1: Planes,
    b1x: Planes,
    b1: Planes,
    d2x: Planes,
    d2: Planes,
    zx: Planes,
    b2: Planes,
}

/// G number `g`'s wires. A column-step G reads the row's input vector; diagonal G `4 + j` reads
/// lanes `j`, `4 + (j+1) mod 4`, `8 + (j+2) mod 4`, `12 + (j+3) mod 4`, which the column-step
/// Gs `j`, `j + 1`, `j + 2`, `j + 3` (mod 4) left as their `A2`, `b2`, `C2` and `d2`.
fn g_wires(g: usize) -> GWires {
    use round::*;
    let base = g_base(g);
    let rot32 = |p: Planes| -> Planes { [p[2].clone(), p[3].clone(), p[0].clone(), p[1].clone()] };
    let (a, b, c, d) = if g < 4 {
        (
            [Lin::col(AI + 2 * g), Lin::col(AI + 2 * g + 1)],
            planes_at(BP + 4 * g),
            [Lin::col(CI + 2 * g), Lin::col(CI + 2 * g + 1)],
            planes_at(DP + 4 * g),
        )
    } else {
        let j = g - 4;
        (
            halves_of(&planes_at(g_base(j) + A2)),
            b2_planes(g_base((j + 1) % 4)),
            halves_of(&planes_at(g_base((j + 2) % 4) + C2)),
            split_rotated(g_base((j + 3) % 4) + D2X, 16),
        )
    };
    let d1x = planes_at(base + D1X);
    GWires {
        a,
        b,
        c,
        d,
        a1: planes_at(base + A1),
        c1: planes_at(base + C1),
        a2: planes_at(base + A2),
        c2: planes_at(base + C2),
        d1: rot32(d1x.clone()),
        d1x,
        b1x: split_planes(base + B1X, 24),
        b1: split_rotated(base + B1X, 24),
        d2x: split_planes(base + D2X, 16),
        d2: split_rotated(base + D2X, 16),
        zx: zx_planes(base),
        b2: b2_planes(base),
    }
}

/// The chain tuple's prefix `(TAG, RND + shift, J or J')`.
fn round_chain_head(shift: i64, next: bool) -> Vec<BusValue> {
    let j = (0..10).fold(Lin::default(), |acc, j| {
        let k = if next { (j + 1) % 10 } else { j };
        acc.plus(&Lin::col(round::E_ + j).scaled(k as i64))
    });
    vec![
        Lin::col(round::TAG).bus(),
        Lin::col(round::RND).plus(&Lin::konst(shift)).bus(),
        j.bus(),
    ]
}

/// `B2L_ROUND`'s 482 interactions, all at multiplicity `MU`: per G the spread lookups of its 40
/// stored plane pieces (each at its width) and of its 16 XOR residuals (doubled); the 32
/// incoming `b`/`d` planes; the chain in and out.
pub fn round_interactions() -> Vec<BusInteraction> {
    use round::*;
    let mu = || Multiplicity::Column(MU);
    let spread = |k: i64, v: Lin| {
        BusInteraction::sender(SPREAD_BUS, mu(), vec![Lin::konst(k).bus(), v.bus()])
    };
    let mut v = Vec::with_capacity(NUM_INTERACTIONS);
    for g in 0..8 {
        let base = g_base(g);
        for off in [A1, C1, A2, C2, D1X] {
            for k in 0..4 {
                v.push(spread(16, Lin::col(base + off + k)));
            }
        }
        for h in 0..2 {
            let c = base + B1X + 4 * h;
            v.push(spread(12, Lin::col(c)));
            v.push(spread(12, Lin::col(c + 1)));
            v.push(spread(4, Lin::col(c + 2)));
            v.push(spread(4, Lin::col(c + 3)));
        }
        for k in 0..8 {
            v.push(spread(8, Lin::col(base + D2X + k)));
        }
        for h in 0..2 {
            v.push(spread(16, Lin::col(base + ZX + 2 * h)));
            v.push(spread(15, Lin::col(base + ZX + 2 * h + 1)));
        }
        // The XORs: `X + Y − Z ∈ 2·S16` plane by plane.
        let w = g_wires(g);
        for (x, y, z) in [
            (&w.d, &w.a1, &w.d1x),
            (&w.b, &w.c1, &w.b1x),
            (&w.d1, &w.a2, &w.d2x),
            (&w.b1, &w.c2, &w.zx),
        ] {
            for k in 0..4 {
                let r = x[k].clone().plus(&y[k]).plus(&z[k].scaled(-1));
                v.push(spread(SPREAD_DBL, r));
            }
        }
    }
    for c in BP..M {
        v.push(spread(16, Lin::col(c)));
    }
    // The chain: the vector before the round in, the vector after it out.
    let mut input = round_chain_head(0, false);
    for lane in 0..16 {
        let halves = match lane {
            0..4 => [Lin::col(AI + 2 * lane), Lin::col(AI + 2 * lane + 1)],
            4..8 => halves_of(&planes_at(BP + 4 * (lane - 4))),
            8..12 => [
                Lin::col(CI + 2 * (lane - 8)),
                Lin::col(CI + 2 * (lane - 8) + 1),
            ],
            _ => halves_of(&planes_at(DP + 4 * (lane - 12))),
        };
        input.extend(halves.iter().map(Lin::bus));
    }
    input.extend((0..32).map(|c| Lin::col(M + c).bus()));
    v.push(BusInteraction::receiver(ROUND_BUS, mu(), input));
    let mut output = round_chain_head(1, true);
    let mut lanes: [Option<[Lin; 2]>; 16] = Default::default();
    for g in 4..8 {
        let w = g_wires(g);
        let [a, b, c, d] = executor::blake2::LANES[g];
        lanes[a] = Some(halves_of(&w.a2));
        lanes[b] = Some(halves_of(&w.b2));
        lanes[c] = Some(halves_of(&w.c2));
        lanes[d] = Some(halves_of(&w.d2));
    }
    for lane in lanes {
        let lane = lane.expect("every lane is a diagonal G's output");
        output.extend(lane.iter().map(Lin::bus));
    }
    output.extend((0..32).map(|c| Lin::col(M + c).bus()));
    v.push(BusInteraction::sender(ROUND_BUS, mu(), output));
    debug_assert_eq!(v.len(), NUM_INTERACTIONS);
    v
}

impl ConstraintSet<F, E> for RoundConstraints {
    /// `K (K − 1)(K − 2)`.
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        let out = round_constraint_exprs(&*b);
        debug_assert_eq!(out.len(), round::NUM_CONSTRAINTS);
        for (id, e) in out.into_iter().enumerate() {
            b.emit_base(id, e);
        }
    }
}

/// The 124 constraints in emission order: `MU` and `E` bits and `Σ E = MU`; per G the two
/// three-addend sums (two half identities, two carries in `{0, 1, 2}` each), the two
/// two-addend sums (carries as expressions, as the guest round) and `ZX`'s two top bits.
fn round_constraint_exprs<B: ConstraintBuilder<F, E>>(b: &B) -> Vec<B::Expr> {
    use crate::tables::types::INV_2_32;
    use round::*;
    let mut out = Vec::with_capacity(NUM_CONSTRAINTS);
    let c = |k: u64| b.const_base(k);
    let m = |col: usize| b.main(0, col);
    let ex = |l: &Lin| l.expr(b);
    let bit = |x: B::Expr| x.clone() * (x - c(1));
    // The message word `SIGMA[j][slot]` selected by `E`, half `h`.
    let select = |slot: usize, h: usize| {
        (0..10).fold(c(0), |acc, j| {
            acc + m(E_ + j) * m(M + 2 * SIGMA[j][slot] + h)
        })
    };
    let two32 = 1u64 << 32;

    out.push(bit(m(MU)));
    let mut sum = c(0);
    for j in 0..10 {
        out.push(bit(m(E_ + j)));
        sum = sum + m(E_ + j);
    }
    out.push(sum - m(MU));

    for g in 0..8 {
        let base = g_base(g);
        let w = g_wires(g);
        let hv = |p: &Planes| -> [B::Expr; 2] {
            let [lo, hi] = halves_of(p);
            [ex(&lo), ex(&hi)]
        };
        let x = [select(2 * g, 0), select(2 * g, 1)];
        let y = [select(2 * g + 1, 0), select(2 * g + 1, 1)];
        let k = |n: usize| m(base + K + n);
        let sum3 = |out: &mut Vec<B::Expr>,
                    [p_lo, p_hi]: [B::Expr; 2],
                    [q_lo, q_hi]: [B::Expr; 2],
                    [r_lo, r_hi]: [B::Expr; 2],
                    [s_lo, s_hi]: [B::Expr; 2],
                    k0: B::Expr,
                    k1: B::Expr| {
            out.push(p_lo + q_lo + r_lo - s_lo - c(two32) * k0.clone());
            out.push(p_hi + q_hi + r_hi + k0.clone() - s_hi - c(two32) * k1.clone());
            for kk in [k0, k1] {
                out.push(kk.clone() * (kk.clone() - c(1)) * (kk - c(2)));
            }
        };
        // `u = p_lo + q_lo − s_lo`, `u (u − B) = 0`; `w = p_hi + q_hi + u / B − s_hi`,
        // `w (w − B) = 0` (the guest round's two-addend sum, `B = 2^32`).
        let sum2 = |out: &mut Vec<B::Expr>,
                    [p_lo, p_hi]: [B::Expr; 2],
                    [q_lo, q_hi]: [B::Expr; 2],
                    [s_lo, s_hi]: [B::Expr; 2]| {
            let u = p_lo + q_lo - s_lo;
            out.push(u.clone() * (u.clone() - c(two32)));
            let wv = p_hi + q_hi + c(INV_2_32) * u - s_hi;
            out.push(wv.clone() * (wv - c(two32)));
        };
        let [a_lo, a_hi] = &w.a;
        let [c_lo, c_hi] = &w.c;
        sum3(
            &mut out,
            [ex(a_lo), ex(a_hi)],
            hv(&w.b),
            x,
            hv(&w.a1),
            k(0),
            k(1),
        );
        sum3(&mut out, hv(&w.a1), hv(&w.b1), y, hv(&w.a2), k(2), k(3));
        sum2(&mut out, [ex(c_lo), ex(c_hi)], hv(&w.d1), hv(&w.c1));
        sum2(&mut out, hv(&w.c1), hv(&w.d2), hv(&w.c2));
        out.push(bit(m(base + ZX + 4)));
        out.push(bit(m(base + ZX + 5)));
    }
    out
}

/// Round `r`'s preprocessed cells for the compression at `tag`.
pub fn round_prep(tag: u64, r: usize) -> [u64; round::PREP_WIDTH] {
    let mut p = [0u64; round::PREP_WIDTH];
    p[round::MU] = 1;
    p[round::TAG] = tag;
    p[round::RND] = r as u64;
    p[round::E_ + r % 10] = 1;
    p
}

fn put_planes(r: &mut [u64], c: usize, x: u64) {
    for h in 0..2 {
        let half = (x >> (32 * h)) as u32;
        r[c + 2 * h] = plane(half, 0);
        r[c + 2 * h + 1] = plane(half, 1);
    }
}

/// [`split_planes`]' cells of `x`.
fn put_split(r: &mut [u64], c: usize, x: u64, low: u32) {
    for h in 0..2 {
        let half = (x >> (32 * h)) as u32;
        let (lo, top) = (half & ((1u32 << low) - 1), half >> low);
        r[c + 4 * h] = plane(lo, 0);
        r[c + 4 * h + 1] = plane(lo, 1);
        r[c + 4 * h + 2] = plane(top, 0);
        r[c + 4 * h + 3] = plane(top, 1);
    }
}

/// `a + b + x mod 2^64` and the carries out of its low and high halves.
fn add3(a: u64, b: u64, x: u64) -> (u64, u64, u64) {
    let lo = (a & 0xffff_ffff) + (b & 0xffff_ffff) + (x & 0xffff_ffff);
    let k0 = lo >> 32;
    let hi = (a >> 32) + (b >> 32) + (x >> 32) + k0;
    (a.wrapping_add(b).wrapping_add(x), k0, hi >> 32)
}

/// One round's cells (`r`, zeroed, [`round::NUM_COLUMNS`] wide): `v` before it, round `index`,
/// message `m`, compression tag `tag`; returns the vector after the round.
pub fn fill_round_row(
    r: &mut [u64],
    tag: u64,
    index: u64,
    v: &[u64; 16],
    m: &[u64; 16],
) -> [u64; 16] {
    use round::*;
    let sigma = (index % 10) as usize;
    r[MU] = 1;
    r[TAG] = tag;
    r[RND] = index;
    r[E_ + sigma] = 1;
    for i in 0..4 {
        r[AI + 2 * i] = v[i] & 0xffff_ffff;
        r[AI + 2 * i + 1] = v[i] >> 32;
        r[CI + 2 * i] = v[8 + i] & 0xffff_ffff;
        r[CI + 2 * i + 1] = v[8 + i] >> 32;
        put_planes(r, BP + 4 * i, v[4 + i]);
        put_planes(r, DP + 4 * i, v[12 + i]);
    }
    for (i, &word) in m.iter().enumerate() {
        r[M + 2 * i] = word & 0xffff_ffff;
        r[M + 2 * i + 1] = word >> 32;
    }
    let s = &SIGMA[sigma];
    let mut w = *v;
    for g in 0..8 {
        let [a, b, c, d] = executor::blake2::LANES[g];
        let base = g_base(g);
        let (x, y) = (m[s[2 * g]], m[s[2 * g + 1]]);
        let (a1, k0, k1) = add3(w[a], w[b], x);
        let d1x = w[d] ^ a1;
        let d1 = d1x.rotate_right(32);
        let c1 = w[c].wrapping_add(d1);
        let b1x = w[b] ^ c1;
        let b1 = b1x.rotate_right(24);
        let (a2, k2, k3) = add3(a1, b1, y);
        let d2x = d1 ^ a2;
        let d2 = d2x.rotate_right(16);
        let c2 = c1.wrapping_add(d2);
        let zx = b1 ^ c2;
        let b2 = zx.rotate_right(63);
        put_planes(r, base + A1, a1);
        put_planes(r, base + C1, c1);
        put_planes(r, base + A2, a2);
        put_planes(r, base + C2, c2);
        put_planes(r, base + D1X, d1x);
        put_split(r, base + B1X, b1x, 24);
        put_split(r, base + D2X, d2x, 16);
        for h in 0..2 {
            let half = (zx >> (32 * h)) as u32;
            let odd = plane(half, 1);
            r[base + ZX + 2 * h] = plane(half, 0);
            r[base + ZX + 2 * h + 1] = odd & ((1 << 30) - 1);
            r[base + ZX + 4 + h] = odd >> 30;
        }
        for (n, k) in [k0, k1, k2, k3].into_iter().enumerate() {
            r[base + K + n] = k;
        }
        w[a] = a2;
        w[b] = b2;
        w[c] = c2;
        w[d] = d2;
    }
    w
}

/// Fill one compression's twelve round rows (`rows`, row-major, [`round::NUM_COLUMNS`] wide, the
/// preprocessed prefix included) from the work vector `v` and message `m`; returns the vector after
/// round 12.
pub fn fill_rounds(rows: &mut [FE], tag: u64, v: &[u64; 16], m: &[u64; 16]) -> [u64; 16] {
    let mut scratch = [0u64; round::NUM_COLUMNS];
    let mut v = *v;
    for r in 0..ROUNDS {
        scratch.fill(0);
        v = fill_round_row(&mut scratch, tag, r as u64, &v, m);
        let row = &mut rows[r * round::NUM_COLUMNS..(r + 1) * round::NUM_COLUMNS];
        for (cell, &x) in row.iter_mut().zip(&scratch) {
            *cell = FE::from(x);
        }
    }
    v
}

// =========================================================================
// The spread table
// =========================================================================

pub mod spread {
    //! `B2L_SPREAD`: preprocessed `[K, S]`, every `s ∈ S_k` for `k` in 16, 15, 12, 8, 4 in that
    //! order (102,672 rows), then `(16, 0)` repeated to [`ROWS`]; one multiplicity column for
    //! `(k, s)` and one for `(`[`super::SPREAD_DBL`]`, 2s)`.
    pub const K: usize = 0;
    pub const S: usize = 1;
    pub const PREP_WIDTH: usize = 2;
    pub const M: usize = 2;
    pub const M2: usize = 3;
    pub const NUM_COLUMNS: usize = 4;
    pub const ROWS: usize = 1 << 17;
    /// The digit counts in row order, each block `2^k` rows from its offset.
    pub const BLOCKS: [(u64, usize); 5] = [
        (16, 0),
        (15, 1 << 16),
        (12, (1 << 16) + (1 << 15)),
        (8, (1 << 16) + (1 << 15) + (1 << 12)),
        (4, (1 << 16) + (1 << 15) + (1 << 12) + (1 << 8)),
    ];
    pub const REAL_ROWS: usize = (1 << 16) + (1 << 15) + (1 << 12) + (1 << 8) + (1 << 4);
}

/// `i`'s bits as base-four digits (the spread of `i`).
pub fn spread_bits(i: u64) -> u64 {
    (0..32).fold(0u64, |acc, j| acc | (((i >> j) & 1) << (2 * j)))
}

/// The digits of a spread value back as bits; `None` when a digit is not 0 or 1.
fn unspread(s: u64) -> Option<u64> {
    if s & 0xAAAA_AAAA_AAAA_AAAA != 0 {
        return None;
    }
    Some((0..32).fold(0u64, |acc, j| acc | (((s >> (2 * j)) & 1) << j)))
}

/// The spread table's preprocessed `(K, S)` at row `r`.
pub fn spread_prep(r: usize) -> [u64; spread::PREP_WIDTH] {
    for &(k, at) in spread::BLOCKS.iter().rev() {
        if r >= at && r < at + (1usize << k) {
            return [k, spread_bits((r - at) as u64)];
        }
    }
    [16, 0]
}

/// The row of a spread lookup `(k, value)`: `(row, doubled)`; `None` for no table row.
pub fn spread_row(k: u64, value: u64) -> Option<(usize, bool)> {
    if k == SPREAD_DBL as u64 {
        if !value.is_multiple_of(2) {
            return None;
        }
        let i = unspread(value / 2)?;
        return (i < 1 << 16).then_some((i as usize, true));
    }
    let &(_, at) = spread::BLOCKS.iter().find(|(d, _)| *d == k)?;
    let i = unspread(value)?;
    (i < 1 << k).then_some((at + i as usize, false))
}

/// The spread table's interactions: `(K, S)` at `M`, `(DBL, 2S)` at `M2`.
pub fn spread_interactions() -> Vec<BusInteraction> {
    vec![
        BusInteraction::receiver(
            SPREAD_BUS,
            Multiplicity::Column(spread::M),
            vec![Lin::col(spread::K).bus(), Lin::col(spread::S).bus()],
        ),
        BusInteraction::receiver(
            SPREAD_BUS,
            Multiplicity::Column(spread::M2),
            vec![
                Lin::konst(SPREAD_DBL).bus(),
                Lin::col(spread::S).scaled(2).bus(),
            ],
        ),
    ]
}

/// Per-row lookup counts for the spread table: `[(k, s), (DBL, 2s)]`.
#[derive(Clone)]
pub struct SpreadHist {
    pub counts: [Vec<u64>; 2],
}

impl Default for SpreadHist {
    fn default() -> Self {
        SpreadHist {
            counts: core::array::from_fn(|_| vec![0u64; spread::ROWS]),
        }
    }
}

impl SpreadHist {
    pub fn merge(mut self, other: &SpreadHist) -> SpreadHist {
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        self
    }

    /// Every spread lookup of one filled round row (the [`round`] cells `row`), counted.
    pub fn count_round_row(&mut self, row: &[u64]) {
        if row[round::MU] == 0 {
            return;
        }
        round_spread_values(row, |k, v| {
            let (r, dbl) = spread_row(k, v).expect("an honest round's spread lookup is a row");
            self.counts[usize::from(dbl)][r] += 1;
        });
    }
}

/// Each spread lookup `(k, value)` of a filled round row, in [`round_interactions`]' order.
fn round_spread_values(row: &[u64], mut f: impl FnMut(u64, u64)) {
    use round::*;
    for g in 0..8 {
        let base = g_base(g);
        for off in [A1, C1, A2, C2, D1X] {
            for k in 0..4 {
                f(16, row[base + off + k]);
            }
        }
        for h in 0..2 {
            let c = base + B1X + 4 * h;
            f(12, row[c]);
            f(12, row[c + 1]);
            f(4, row[c + 2]);
            f(4, row[c + 3]);
        }
        for k in 0..8 {
            f(8, row[base + D2X + k]);
        }
        for h in 0..2 {
            f(16, row[base + ZX + 2 * h]);
            f(15, row[base + ZX + 2 * h + 1]);
        }
    }
    // The residuals, from the words: `X + Y − Z = 2·(X ∧ Y)` digit by digit.
    for g in 0..8 {
        let w = g_wires(g);
        for (x, y) in [(&w.d, &w.a1), (&w.b, &w.c1), (&w.d1, &w.a2), (&w.b1, &w.c2)] {
            for k in 0..4 {
                let xv = eval_lin(&x[k], row);
                let yv = eval_lin(&y[k], row);
                f(SPREAD_DBL as u64, 2 * (xv & yv));
            }
        }
    }
    for &plane in &row[BP..M] {
        f(16, plane);
    }
}

/// The spread table's row offsets of the `S16`, `S15`, `S12`, `S8` and `S4` blocks.
const AT16: usize = spread::BLOCKS[0].1;
const AT15: usize = spread::BLOCKS[1].1;
const AT12: usize = spread::BLOCKS[2].1;
const AT8: usize = spread::BLOCKS[3].1;
const AT4: usize = spread::BLOCKS[4].1;

/// A word's four planes counted as `S16` lookups.
fn count16(single: &mut [u64], x: u64) {
    for h in 0..2 {
        let half = (x >> (32 * h)) as u32;
        single[AT16 + bits_of(half, 0)] += 1;
        single[AT16 + bits_of(half, 1)] += 1;
    }
}

/// The XOR residual of words `x` and `y` counted as doubled lookups: `X + Y − Z = 2·(X ∧ Y)`
/// plane by plane.
fn count_residual(dbl: &mut [u64], x: u64, y: u64) {
    let z = x & y;
    for h in 0..2 {
        let half = (z >> (32 * h)) as u32;
        dbl[bits_of(half, 0)] += 1;
        dbl[bits_of(half, 1)] += 1;
    }
}

/// [`SpreadHist::count_round_row`]'s counts of round `index` straight from its words, no row
/// filled: the work vector `v` before it and the message `m`. Returns the vector after it (as
/// [`fill_round_row`]).
fn count_round_words(hist: &mut SpreadHist, index: u64, v: &[u64; 16], m: &[u64; 16]) -> [u64; 16] {
    let [single, dbl] = &mut hist.counts;
    for i in 0..4 {
        count16(single, v[4 + i]);
        count16(single, v[12 + i]);
    }
    let s = &SIGMA[(index % 10) as usize];
    let mut w = *v;
    for g in 0..8 {
        let [a, b, c, d] = executor::blake2::LANES[g];
        let (x, y) = (m[s[2 * g]], m[s[2 * g + 1]]);
        let (a1, _, _) = add3(w[a], w[b], x);
        let d1x = w[d] ^ a1;
        let d1 = d1x.rotate_right(32);
        let c1 = w[c].wrapping_add(d1);
        let b1x = w[b] ^ c1;
        let b1 = b1x.rotate_right(24);
        let (a2, _, _) = add3(a1, b1, y);
        let d2x = d1 ^ a2;
        let d2 = d2x.rotate_right(16);
        let c2 = c1.wrapping_add(d2);
        let zx = b1 ^ c2;
        for word in [a1, c1, a2, c2, d1x] {
            count16(single, word);
        }
        for h in 0..2 {
            let bh = (b1x >> (32 * h)) as u32;
            single[AT12 + bits_of(bh & 0x00FF_FFFF, 0)] += 1;
            single[AT12 + bits_of(bh & 0x00FF_FFFF, 1)] += 1;
            single[AT4 + bits_of(bh >> 24, 0)] += 1;
            single[AT4 + bits_of(bh >> 24, 1)] += 1;
            let dh = (d2x >> (32 * h)) as u32;
            single[AT8 + bits_of(dh & 0xFFFF, 0)] += 1;
            single[AT8 + bits_of(dh & 0xFFFF, 1)] += 1;
            single[AT8 + bits_of(dh >> 16, 0)] += 1;
            single[AT8 + bits_of(dh >> 16, 1)] += 1;
            let zh = (zx >> (32 * h)) as u32;
            single[AT16 + bits_of(zh, 0)] += 1;
            single[AT15 + (bits_of(zh, 1) & 0x7FFF)] += 1;
        }
        count_residual(dbl, w[d], a1);
        count_residual(dbl, w[b], c1);
        count_residual(dbl, d1, a2);
        count_residual(dbl, b1, c2);
        w[a] = a2;
        w[b] = zx.rotate_right(63);
        w[c] = c2;
        w[d] = d2;
    }
    w
}

/// A linear form on a row of small integers (every term here is nonnegative).
fn eval_lin(l: &Lin, row: &[u64]) -> u64 {
    l.terms
        .iter()
        .fold(l.constant as u64, |acc, &(c, k)| acc + row[c] * k as u64)
}

/// The spread table's preprocessed columns, row-major (`[K, S]` a row).
pub fn spread_prep_data() -> Vec<FE> {
    (0..spread::ROWS)
        .flat_map(|r| spread_prep(r).map(FE::from))
        .collect()
}

/// One compression's round spread lookups counted into `hist`: its twelve rounds refilled
/// natively from its instruction group `prep` and record `values`.
pub fn count_compression_spread(prep: &[FE], values: &B2lValues, hist: &mut SpreadHist) {
    let (_, mut v, m) = compression_start(prep, values);
    for r in 0..ROUNDS {
        v = count_round_words(hist, r as u64, &v, &m);
    }
}

/// [`count_compression_spread`] the slow way, every round row filled and its lookups read back
/// through the AIR's wiring ([`SpreadHist::count_round_row`]): the reference the word count is
/// tested against.
#[cfg(all(test, any(feature = "blake2b-256", feature = "blake2b-320")))]
pub fn count_compression_spread_rows(prep: &[FE], values: &B2lValues, hist: &mut SpreadHist) {
    let (tag, mut v, m) = compression_start(prep, values);
    let mut row = [0u64; round::NUM_COLUMNS];
    for r in 0..ROUNDS {
        row.fill(0);
        v = fill_round_row(&mut row, tag, r as u64, &v, &m);
        hist.count_round_row(&row);
    }
}

/// The spread table's rows from its counts.
pub fn spread_rows(hist: &SpreadHist) -> Vec<[u64; spread::NUM_COLUMNS]> {
    (0..spread::ROWS)
        .map(|r| {
            let [k, s] = spread_prep(r);
            [k, s, hist.counts[0][r], hist.counts[1][r]]
        })
        .collect()
}

// =========================================================================
// The head row
// =========================================================================

pub mod head {
    //! `B2L_HEAD` columns: the preprocessed instruction group, then the block, the chaining
    //! value, the final state, the feed-forward and the felt canonicity witnesses.
    pub const MU: usize = 0;
    /// The compression's tag on the round chain.
    pub const TAG: usize = 1;
    /// The chaining value is the parameter-block IV (no `h` read).
    pub const IVF: usize = 2;
    /// Half `k` (bytes `64k..64k + 64`) of the block is 16 `u32` lanes in four words
    /// (`MADDR + 4k ..`): `LANES + k`.
    pub const LANES: usize = 3;
    /// Half `k` of the block is 8 field elements in two words (`MADDR + 4k ..`), each its
    /// canonical value's eight big-endian bytes: `FELTS + k`.
    pub const FELTS: usize = 5;
    /// `v12 = IV[4] ⊕ t` as two halves: the program fixes the byte counter `t`.
    pub const V12: usize = 7;
    /// The final-block flag: `v14 = ¬IV[6]` when set.
    pub const FINAL: usize = 9;
    /// The chaining value's four words; 0 under `IVF`.
    pub const HADDR: usize = 10;
    /// The block's words: four a half under its lanes mode, the first two of the half's four
    /// under its felts mode.
    pub const MADDR: usize = 14;
    /// `h'`'s four words and their read counts.
    pub const OADDR: usize = 22;
    pub const OCNT: usize = 26;
    /// The tail word `(h'_8, h'_9, 0, 0)` (a 40-byte digest's third) and its read count.
    pub const TADDR: usize = 30;
    pub const TCNT: usize = 31;
    /// The first 32 digest bytes reversed, two words, and their read counts.
    pub const RADDR: usize = 32;
    pub const RCNT: usize = 34;
    /// The data-counter mode: the byte counter is `base + DT`, `base` the counter word at
    /// `CADDR` (`(x0, x1, 0, 0)`, `base = x0 + 2^32·x1`), not the preprocessed `V12` (zero then).
    pub const CTR: usize = 36;
    /// The counter word's address (0 unless `CTR`).
    pub const CADDR: usize = 37;
    /// The byte-count transition `Δ < 2^32` added to the counter word (0 unless `CTR`).
    pub const DT: usize = 38;
    pub const PREP_WIDTH: usize = 39;

    /// The 128 block bytes, in message order.
    pub const MB: usize = PREP_WIDTH;
    /// `h`, 8 words of 8 bytes.
    pub const HB: usize = MB + 128;
    /// The state after 12 rounds, 16 words of 8 bytes.
    pub const FS: usize = HB + 64;
    /// `h ⊕ v[0..8]`, 64 bytes.
    pub const TX: usize = FS + 128;
    /// `h' = h ⊕ v[0..8] ⊕ v[8..16]`, 64 bytes.
    pub const OB: usize = TX + 64;
    /// Per felt: the "high half is maximal" flag, then the inverse witness.
    pub const CZ: usize = OB + 64;
    pub const CG: usize = CZ + 16;
    /// Under `CTR`: the counter `t`'s eight little-endian bytes (0 otherwise).
    pub const TB: usize = CG + 16;
    /// Under `CTR`: `v12 = IV[4] ⊕ t`'s eight bytes; 0 otherwise (constrained).
    pub const VB: usize = TB + 8;
    /// Under `CTR`: the carry of `x0 + DT` out of the low `u32`.
    pub const CY: usize = VB + 8;
    pub const NUM_COLUMNS: usize = CY + 1;
    pub const MAIN_COLUMNS: usize = NUM_COLUMNS - PREP_WIDTH;
}

/// The parameter block's IV for an unkeyed sequential hash of `outlen` bytes (RFC 7693 §2.5):
/// `h[0] = IV[0] ⊕ 0x0101_0000 ⊕ outlen`.
pub fn param_iv(outlen: usize) -> [u64; 8] {
    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ outlen as u64;
    h
}

/// `u32` half `j` (`0..2·words`) of the little-endian words whose bytes start at `col`.
fn half_at(col: usize, j: usize) -> Lin {
    (0..4).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(col + 4 * j + k).scaled(1 << (8 * k)))
    })
}

/// Felt `f` of a felt-mode block: its 8 bytes big-endian.
fn felt_value(f: usize) -> Lin {
    (0..8).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(head::MB + 8 * f + k).scaled(1i64 << (8 * (7 - k))))
    })
}

/// The high (`half = 0`) or low (`half = 1`) `u32` of felt `f`.
fn felt_half(f: usize, half: usize) -> Lin {
    (0..4).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(head::MB + 8 * f + 4 * half + k).scaled(1i64 << (8 * (3 - k))))
    })
}

fn konst_halves(w: u64) -> [Lin; 2] {
    [
        Lin::konst((w & 0xFFFF_FFFF) as i64),
        Lin::konst((w >> 32) as i64),
    ]
}

/// The chain tuple: `[tag, round, round mod 10, v halves (32), m halves (32)]` (the guest's
/// `Blake2bChain` order).
fn chain_token(tag: Lin, rnd: usize, v: &[Lin; 32], m: &[Lin; 32]) -> Vec<BusValue> {
    let mut out = vec![
        tag.bus(),
        Lin::konst(rnd as i64).bus(),
        Lin::konst((rnd % 10) as i64).bus(),
    ];
    out.extend(v.iter().map(Lin::bus));
    out.extend(m.iter().map(Lin::bus));
    out
}

fn mem_token(addr: usize, lanes: [Lin; 4]) -> Vec<BusValue> {
    let mut v = vec![Lin::col(addr).bus()];
    v.extend(lanes.iter().map(Lin::bus));
    v
}

fn xor_tuple(a: Lin, b: Lin, c: Lin) -> Vec<BusValue> {
    vec![Lin::konst(OP_XOR).bus(), a.bus(), b.bus(), c.bus()]
}

/// Lane `l` of reversed-digest word `w`: digest bytes `31 − (16w + 4l + k)`, `k = 0..4`,
/// little-endian.
fn reversed_lane(w: usize, l: usize) -> Lin {
    (0..4).fold(Lin::default(), |acc, k| {
        acc.plus(&Lin::col(head::OB + 31 - (16 * w + 4 * l + k)).scaled(1 << (8 * k)))
    })
}

/// `B2L_HEAD`'s interactions: the chain's round-0 send and round-12 receive, 64 message byte
/// pairs, 128 feed-forward XORs, the memory reads and writes, and the data-counter mode's nine
/// ([`counter_interactions`]). 226 in all.
pub fn head_interactions() -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(head::MU);
    let mut out = Vec::with_capacity(220);

    let m: [Lin; 32] = core::array::from_fn(|j| half_at(head::MB, j));
    // v before round 0: h, IV[0..4], IV[4] ⊕ t, IV[5], IV[6] (¬ when final), IV[7]. `IV[4] ⊕ t`
    // is the preprocessed `V12` plus the data-counter bytes `VB` (zero on an immediate row).
    let v0: [Lin; 32] = core::array::from_fn(|j| {
        let (lane, half) = (j / 2, j % 2);
        match lane {
            0..8 => half_at(head::HB, j),
            12 => Lin::col(head::V12 + half).plus(&half_at(head::VB, half)),
            14 => {
                let (iv, neg) = (konst_halves(IV[6]), konst_halves(!IV[6]));
                let delta = neg[half].constant - iv[half].constant;
                iv[half].clone().plus(&Lin::col(head::FINAL).scaled(delta))
            }
            _ => konst_halves(IV[lane - 8])[half].clone(),
        }
    });
    out.push(BusInteraction::sender(
        ROUND_BUS,
        mu(),
        chain_token(Lin::col(head::TAG), 0, &v0, &m),
    ));
    let fs: [Lin; 32] = core::array::from_fn(|j| half_at(head::FS, j));
    out.push(BusInteraction::receiver(
        ROUND_BUS,
        mu(),
        chain_token(Lin::col(head::TAG), ROUNDS, &fs, &m),
    ));

    // Range: the 128 block bytes in pairs.
    for j in 0..64 {
        out.push(BusInteraction::sender(
            XOR_BUS,
            mu(),
            vec![
                Lin::konst(OP_PAIR).bus(),
                Lin::col(head::MB + 2 * j).bus(),
                Lin::col(head::MB + 2 * j + 1).bus(),
            ],
        ));
    }
    // The feed-forward, byte by byte: TX = h ⊕ v_lo, OB = TX ⊕ v_hi.
    for k in 0..64 {
        out.push(BusInteraction::sender(
            XOR_BUS,
            mu(),
            xor_tuple(
                Lin::col(head::HB + k),
                Lin::col(head::FS + k),
                Lin::col(head::TX + k),
            ),
        ));
        out.push(BusInteraction::sender(
            XOR_BUS,
            mu(),
            xor_tuple(
                Lin::col(head::TX + k),
                Lin::col(head::FS + 64 + k),
                Lin::col(head::OB + k),
            ),
        ));
    }

    // Memory: the chaining value (unless IV), the block in one of its two modes, h' and the tail.
    for w in 0..4 {
        out.push(BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Diff(head::MU, head::IVF),
            mem_token(
                head::HADDR + w,
                core::array::from_fn(|l| half_at(head::HB, 4 * w + l)),
            ),
        ));
    }
    for w in 0..8 {
        out.push(BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Column(head::LANES + w / 4),
            mem_token(
                head::MADDR + w,
                core::array::from_fn(|l| half_at(head::MB, 4 * w + l)),
            ),
        ));
    }
    for j in 0..4 {
        let (k, w) = (j / 2, j % 2);
        out.push(BusInteraction::receiver(
            BusId::LfmMem,
            Multiplicity::Column(head::FELTS + k),
            mem_token(
                head::MADDR + 4 * k + w,
                core::array::from_fn(|l| felt_value(4 * j + l)),
            ),
        ));
    }
    for w in 0..4 {
        out.push(BusInteraction::sender(
            BusId::LfmMem,
            Multiplicity::Column(head::OCNT + w),
            mem_token(
                head::OADDR + w,
                core::array::from_fn(|l| half_at(head::OB, 4 * w + l)),
            ),
        ));
    }
    out.push(BusInteraction::sender(
        BusId::LfmMem,
        Multiplicity::Column(head::TCNT),
        mem_token(
            head::TADDR,
            [
                half_at(head::OB, 8),
                half_at(head::OB, 9),
                Lin::konst(0),
                Lin::konst(0),
            ],
        ),
    ));
    for w in 0..2 {
        out.push(BusInteraction::sender(
            BusId::LfmMem,
            Multiplicity::Column(head::RCNT + w),
            mem_token(
                head::RADDR + w,
                core::array::from_fn(|l| reversed_lane(w, l)),
            ),
        ));
    }
    out.extend(counter_interactions());
    out
}

/// The data-counter mode's nine interactions, at multiplicity `CTR`: `VB = IV[4] ⊕ TB` byte by
/// byte (each lookup also range-checks its `TB` and `VB` byte), and the counter word's read
/// `(CADDR, t_lo + 2^32·CY − DT, t_hi − CY, 0, 0)` with `t_lo`, `t_hi` the `u32`s of `TB`.
fn counter_interactions() -> Vec<BusInteraction> {
    let ctr = || Multiplicity::Column(head::CTR);
    let mut out: Vec<BusInteraction> = (0..8)
        .map(|k| {
            let iv = ((IV[4] >> (8 * k)) & 0xFF) as i64;
            BusInteraction::sender(
                XOR_BUS,
                ctr(),
                xor_tuple(
                    Lin::col(head::TB + k),
                    Lin::konst(iv),
                    Lin::col(head::VB + k),
                ),
            )
        })
        .collect();
    let x0 = half_at(head::TB, 0)
        .plus(&Lin::col(head::CY).scaled(1i64 << 32))
        .plus(&Lin::col(head::DT).scaled(-1));
    let x1 = half_at(head::TB, 1).plus(&Lin::col(head::CY).scaled(-1));
    out.push(BusInteraction::receiver(
        BusId::LfmMem,
        ctr(),
        mem_token(head::CADDR, [x0, x1, Lin::konst(0), Lin::konst(0)]),
    ));
    out
}

pub const HEAD_INTERACTIONS: usize = 2 + 64 + 128 + 4 + 8 + 4 + 4 + 1 + 2 + 9;

/// `B2L_HEAD`'s constraints: the parameter-block IV under `IVF` (64, degree 2), felt
/// canonicity under the felt mode (48, degree 3), the data-counter bytes zero off `CTR` (8,
/// degree 2) and the counter carry a bit (1, degree 2).
#[derive(Clone, Copy, Debug)]
pub struct HeadConstraints {
    /// The digest length the parameter block names: 32 or 40.
    pub outlen: usize,
    /// A test's mutation: the IV pins return zero.
    pub drop_iv: bool,
}

impl HeadConstraints {
    pub fn new(outlen: usize) -> Self {
        assert!(outlen == 32 || outlen == 40, "a 32- or 40-byte BLAKE2b");
        HeadConstraints {
            outlen,
            drop_iv: false,
        }
    }
}

pub const HEAD_CONSTRAINTS: usize = 64 + 48 + 8 + 1;

const MAX_HALF: i64 = 0xFFFF_FFFF;

impl ConstraintSet<F, E> for HeadConstraints {
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        let mut idx = 0usize;
        let iv = param_iv(self.outlen);
        for (i, &w) in iv.iter().enumerate() {
            for k in 0..8 {
                let byte = ((w >> (8 * k)) & 0xFF) as i64;
                let d = Lin::col(head::HB + 8 * i + k).plus(&Lin::konst(-byte));
                let e = if self.drop_iv {
                    b.zero()
                } else {
                    Lin::col(head::IVF).expr(b) * d.expr(b)
                };
                b.emit_base(idx, e);
                idx += 1;
            }
        }
        // `v < p ⟺ ¬(hi = 2³²−1 ∧ lo ≠ 0)` for halves known `u32` (B3L's idiom).
        for f in 0..16 {
            let mode = b.main(0, head::FELTS + f / 8);
            let z = b.main(0, head::CZ + f);
            let ginv = b.main(0, head::CG + f);
            let g = Lin::konst(MAX_HALF)
                .plus(&felt_half(f, 0).scaled(-1))
                .expr(b);
            let lo = felt_half(f, 1).expr(b);
            b.emit_base(idx, mode.clone() * z.clone() * g.clone());
            let one = b.one();
            b.emit_base(idx + 1, mode.clone() * (one - z.clone() - g * ginv));
            b.emit_base(idx + 2, mode * z * lo);
            idx += 3;
        }
        // An immediate row's `v12` is its preprocessed `V12`: the data-counter bytes are zero
        // unless `CTR` (they enter the round-0 token on every row).
        for k in 0..8 {
            let not_ctr = b.one() - b.main(0, head::CTR);
            let e = not_ctr * b.main(0, head::VB + k);
            b.emit_base(idx, e);
            idx += 1;
        }
        let cy = b.main(0, head::CY);
        let e = cy.clone() * (cy - b.one());
        b.emit_base(idx, e);
        idx += 1;
        debug_assert_eq!(idx, HEAD_CONSTRAINTS);
    }
}

// =========================================================================
// Operations and the witness
// =========================================================================

/// How a 64-byte half of the block is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    /// 16 `u32` lanes in four words.
    Lanes,
    /// 8 field elements in two words, each its canonical value's eight big-endian bytes.
    Felts,
}

/// A data-counter compression's counter word: its address and the count it holds, the byte
/// counter being `base + Δ` for the op's transition `Δ < 2^32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B2lCounter {
    pub addr: u64,
    pub base: u64,
}

impl B2lCounter {
    /// The counter word `(base_lo, base_hi, 0, 0)`.
    pub fn word(&self) -> [u64; 4] {
        [self.base & 0xFFFF_FFFF, self.base >> 32, 0, 0]
    }
}

/// One compression as a program would issue it.
#[derive(Clone, Debug)]
pub struct B2lOp {
    /// The chaining value; ignored (the parameter-block IV used) when `iv`.
    pub h: [u64; 8],
    pub iv: bool,
    /// The digest length the parameter block names (32 or 40).
    pub outlen: usize,
    /// The block, zero-padded.
    pub block: [u8; BLOCK_BYTES],
    /// The byte counter after this block.
    pub t: u64,
    /// The data-counter mode: `t` is the word's count plus the immediate `t − base`; `None`
    /// for the immediate mode (`t` a program constant).
    pub ctr: Option<B2lCounter>,
    pub last: bool,
    pub halves: [Half; 2],
    pub h_addr: [u64; 4],
    pub m_addr: [u64; 8],
    pub out_addr: [u64; 4],
    pub out_cnt: [u64; 4],
    pub tail_addr: u64,
    pub tail_cnt: u64,
    pub rev_addr: [u64; 2],
    pub rev_cnt: [u64; 2],
}

impl B2lOp {
    pub fn chaining_value(&self) -> [u64; 8] {
        if self.iv {
            param_iv(self.outlen)
        } else {
            self.h
        }
    }

    pub fn message(&self) -> [u64; 16] {
        core::array::from_fn(|i| {
            u64::from_le_bytes(self.block[8 * i..8 * i + 8].try_into().expect("8 bytes"))
        })
    }

    /// The work vector before round 0.
    pub fn v0(&self) -> [u64; 16] {
        executor::blake2::init(&self.chaining_value(), [self.t, 0], self.last)
    }

    /// `h'`, the compression's output.
    pub fn output(&self) -> [u64; 8] {
        let mut h = self.chaining_value();
        executor::blake2::compress(
            ROUNDS as u32,
            &mut h,
            &self.message(),
            [self.t, 0],
            self.last,
        );
        h
    }

    /// The head row's instruction group for this op at `tag`.
    pub fn prep(&self, tag: u64) -> [FE; head::PREP_WIDTH] {
        let mut row = [FE::zero(); head::PREP_WIDTH];
        row[head::MU] = FE::one();
        row[head::TAG] = FE::from(tag);
        row[head::IVF] = FE::from(u64::from(self.iv));
        for k in 0..2 {
            row[head::LANES + k] = FE::from(u64::from(self.halves[k] == Half::Lanes));
            row[head::FELTS + k] = FE::from(u64::from(self.halves[k] == Half::Felts));
        }
        match self.ctr {
            None => {
                let v12 = IV[4] ^ self.t;
                row[head::V12] = FE::from(v12 & 0xFFFF_FFFF);
                row[head::V12 + 1] = FE::from(v12 >> 32);
            }
            Some(c) => {
                let delta = self.t - c.base;
                assert!(delta < 1 << 32, "a counter transition below 2^32");
                row[head::CTR] = FE::one();
                row[head::CADDR] = FE::from(c.addr);
                row[head::DT] = FE::from(delta);
            }
        }
        row[head::FINAL] = FE::from(u64::from(self.last));
        for w in 0..4 {
            row[head::HADDR + w] = FE::from(self.h_addr[w]);
            row[head::OADDR + w] = FE::from(self.out_addr[w]);
            row[head::OCNT + w] = FE::from(self.out_cnt[w]);
        }
        for w in 0..8 {
            row[head::MADDR + w] = FE::from(self.m_addr[w]);
        }
        row[head::TADDR] = FE::from(self.tail_addr);
        row[head::TCNT] = FE::from(self.tail_cnt);
        for w in 0..2 {
            row[head::RADDR + w] = FE::from(self.rev_addr[w]);
            row[head::RCNT + w] = FE::from(self.rev_cnt[w]);
        }
        row
    }

    /// The memory words this op reads for its block and its counter, as `(address, lanes)`: what
    /// a program's memory must hold there.
    pub fn block_reads(&self) -> Vec<(u64, [u64; 4])> {
        let mut out: Vec<(u64, [u64; 4])> = self.ctr.iter().map(|c| (c.addr, c.word())).collect();
        for (k, half) in self.halves.iter().enumerate() {
            let bytes = &self.block[64 * k..64 * k + 64];
            match half {
                Half::Lanes => {
                    for w in 0..4 {
                        out.push((
                            self.m_addr[4 * k + w],
                            core::array::from_fn(|l| {
                                let at = 16 * w + 4 * l;
                                u64::from(u32::from_le_bytes(
                                    bytes[at..at + 4].try_into().expect("4 bytes"),
                                ))
                            }),
                        ));
                    }
                }
                Half::Felts => {
                    for w in 0..2 {
                        out.push((
                            self.m_addr[4 * k + w],
                            core::array::from_fn(|l| {
                                let at = 32 * w + 8 * l;
                                u64::from_be_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
                            }),
                        ));
                    }
                }
            }
        }
        out
    }
}

fn set_bytes8(row: &mut [FE], col: usize, w: u64) {
    for k in 0..8 {
        row[col + k] = FE::from((w >> (8 * k)) & 0xFF);
    }
}

/// Fill one head row from its instruction group `prep`, the op's values and the final state `fs`
/// (the vector after round 12).
pub fn fill_head(row: &mut [FE], prep: &[FE], op: &B2lOp, fs: &[u64; 16]) {
    let values = B2lValues {
        h: op.chaining_value(),
        block: op.block,
        t: op.t,
    };
    fill_head_values(row, prep, &values, fs);
}

/// The final flag a head row's instruction group names.
pub fn prep_last(prep: &[FE]) -> bool {
    prep[head::FINAL] == FE::one()
}

/// One compression's head row and twelve round rows from its instruction group `prep` (a
/// compiled program's `B2L_HEAD` row) and the executor's record `values`.
pub fn fill_compression(head_row: &mut [FE], rounds: &mut [FE], prep: &[FE], values: &B2lValues) {
    let (tag, v0, m) = compression_start(prep, values);
    let fs = fill_rounds(rounds, tag, &v0, &m);
    fill_head_values(head_row, prep, values, &fs);
}

/// A compression's tag, its work vector before round 0 and its message words, from its
/// instruction group `prep` and record `values`.
fn compression_start(prep: &[FE], values: &B2lValues) -> (u64, [u64; 16], [u64; 16]) {
    let (t, last) = (values.t, prep_last(prep));
    let tag = prep[head::TAG].canonical();
    let m: [u64; 16] = core::array::from_fn(|i| {
        u64::from_le_bytes(values.block[8 * i..8 * i + 8].try_into().expect("8 bytes"))
    });
    (tag, executor::blake2::init(&values.h, [t, 0], last), m)
}

/// A compression's round record (`multilinear::records::B2lRoundOp`) from its instruction group
/// `prep` and record `values`: what the card's `B2L_ROUND` and `B2L_SPREAD` fills read.
pub fn round_op(prep: &[FE], values: &B2lValues) -> multilinear::records::B2lRoundOp {
    let (t, last) = (values.t, prep_last(prep));
    multilinear::records::B2lRoundOp {
        h: values.h,
        m: core::array::from_fn(|i| {
            u64::from_le_bytes(values.block[8 * i..8 * i + 8].try_into().expect("8 bytes"))
        }),
        t,
        last: u64::from(last),
        tag: prep[head::TAG].canonical(),
    }
}

/// The work vector before round 0 of a round record.
fn op_start(op: &multilinear::records::B2lRoundOp) -> [u64; 16] {
    executor::blake2::init(&op.h, [op.t, 0], op.last != 0)
}

/// [`fill_compression_rounds`] from a round record.
pub fn fill_op_rounds(rounds: &mut [FE], op: &multilinear::records::B2lRoundOp) {
    fill_rounds(rounds, op.tag, &op_start(op), &op.m);
}

/// [`count_compression_spread`] from a round record.
pub fn count_op_spread(op: &multilinear::records::B2lRoundOp, hist: &mut SpreadHist) {
    let mut v = op_start(op);
    for r in 0..ROUNDS {
        v = count_round_words(hist, r as u64, &v, &op.m);
    }
}

/// [`fill_compression`]'s twelve round rows alone.
pub fn fill_compression_rounds(rounds: &mut [FE], prep: &[FE], values: &B2lValues) {
    let (tag, v0, m) = compression_start(prep, values);
    fill_rounds(rounds, tag, &v0, &m);
}

/// [`fill_compression`]'s head row alone: the final state computed natively, no round rows.
pub fn fill_compression_head(head_row: &mut [FE], prep: &[FE], values: &B2lValues) {
    let fs = compression_head_state(prep, values);
    fill_head_values(head_row, prep, values, &fs);
}

fn compression_head_state(prep: &[FE], values: &B2lValues) -> [u64; 16] {
    let (_, v0, m) = compression_start(prep, values);
    executor::blake2::rounds_from(v0, &m, 0, ROUNDS as u64)
}

/// Fill the head before batch-inverting its nonzero canonicity witnesses.
pub(super) fn fill_compression_head_uninverted(row: &mut [FE], prep: &[FE], values: &B2lValues) {
    let fs = compression_head_state(prep, values);
    fill_head_values_with(row, prep, values, &fs, std::convert::identity);
}

/// [`fill_head`] from the recorded values.
pub fn fill_head_values(row: &mut [FE], prep: &[FE], values: &B2lValues, fs: &[u64; 16]) {
    fill_head_values_with(row, prep, values, fs, |g| g.inv().expect("nonzero"));
}

fn fill_head_values_with(
    row: &mut [FE],
    prep: &[FE],
    values: &B2lValues,
    fs: &[u64; 16],
    witness: impl Fn(FE) -> FE,
) {
    let op = values;
    row[..head::PREP_WIDTH].copy_from_slice(&prep[..head::PREP_WIDTH]);
    for (k, &byte) in op.block.iter().enumerate() {
        row[head::MB + k] = FE::from(u64::from(byte));
    }
    let h = op.h;
    for i in 0..8 {
        set_bytes8(row, head::HB + 8 * i, h[i]);
        set_bytes8(row, head::FS + 8 * i, fs[i]);
        set_bytes8(row, head::FS + 64 + 8 * i, fs[8 + i]);
        set_bytes8(row, head::TX + 8 * i, h[i] ^ fs[i]);
        set_bytes8(row, head::OB + 8 * i, h[i] ^ fs[i] ^ fs[8 + i]);
    }
    for f in 0..16 {
        let hi = u32::from_be_bytes(op.block[8 * f..8 * f + 4].try_into().expect("4 bytes"));
        let g = u64::from(0xFFFF_FFFFu32 - hi);
        if g == 0 {
            row[head::CZ + f] = FE::one();
        } else {
            row[head::CG + f] = witness(FE::from(g));
        }
    }
    if prep[head::CTR] == FE::one() {
        // `t`, `IV[4] ⊕ t`, and the carry of `base_lo + Δ` (`base = t − Δ`).
        let delta = prep[head::DT].canonical();
        set_bytes8(row, head::TB, op.t);
        set_bytes8(row, head::VB, IV[4] ^ op.t);
        let base = op.t.wrapping_sub(delta);
        row[head::CY] = FE::from(((base & 0xFFFF_FFFF) + delta) >> 32);
    } else {
        // An immediate row's counter columns are zero (`VB` by constraint), whatever the row
        // held before.
        row[head::TB..=head::CY].fill(FE::zero());
    }
}

/// The compressions of an unkeyed sequential BLAKE2b of `msg` with an `outlen`-byte digest, as
/// lane-mode ops chained through memory: block `i` reads `h` at words `base + 16i ..` and writes
/// `h'` at `base + 16(i + 1) ..` (read once unless last); the last writes its digest's words and
/// tail with zero read counts. An empty message is one zero block at counter 0.
pub fn hash_ops(msg: &[u8], outlen: usize, base: u64) -> Vec<B2lOp> {
    hash_ops_with(msg, outlen, base, |_| [Half::Lanes; 2])
}

/// [`hash_ops`] with block `i`'s half modes `halves(i)`.
pub fn hash_ops_with(
    msg: &[u8],
    outlen: usize,
    base: u64,
    halves: impl Fn(usize) -> [Half; 2],
) -> Vec<B2lOp> {
    let n = msg.len().div_ceil(BLOCK_BYTES).max(1);
    let mut ops: Vec<B2lOp> = Vec::with_capacity(n);
    let mut h = param_iv(outlen);
    for i in 0..n {
        let start = BLOCK_BYTES * i;
        let end = (start + BLOCK_BYTES).min(msg.len());
        let mut block = [0u8; BLOCK_BYTES];
        block[..end - start].copy_from_slice(&msg[start..end]);
        let last = i == n - 1;
        let at = |j: u64| -> [u64; 4] { core::array::from_fn(|w| base + 16 * j + w as u64) };
        let op = B2lOp {
            h,
            iv: i == 0,
            outlen,
            block,
            t: end as u64,
            ctr: None,
            last,
            halves: halves(i),
            h_addr: if i == 0 { [0; 4] } else { at(i as u64) },
            m_addr: core::array::from_fn(|w| 1_000_000 + 8 * i as u64 + w as u64),
            out_addr: at(i as u64 + 1),
            out_cnt: [u64::from(!last); 4],
            tail_addr: base + 16 * (i as u64 + 1) + 4,
            tail_cnt: 0,
            rev_addr: [
                base + 16 * (i as u64 + 1) + 5,
                base + 16 * (i as u64 + 1) + 6,
            ],
            rev_cnt: [0; 2],
        };
        h = op.output();
        ops.push(op);
    }
    ops
}

/// One `B2L_HEAD` row's values as the executor records them: the chaining value (the
/// parameter-block IV on an IV row), the block and the byte counter (the program's constant on
/// an immediate row, the counter word's count plus the transition on a data-counter row).
/// Everything else is the program's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct B2lValues {
    pub h: [u64; 8],
    pub block: [u8; BLOCK_BYTES],
    pub t: u64,
}

impl B2lValues {
    /// `h'` under the recorded counter and the final flag `last`.
    pub fn output(&self, last: bool) -> [u64; 8] {
        let mut h = self.h;
        let m: [u64; 16] = core::array::from_fn(|i| {
            u64::from_le_bytes(self.block[8 * i..8 * i + 8].try_into().expect("8 bytes"))
        });
        executor::blake2::compress(ROUNDS as u32, &mut h, &m, [self.t, 0], last);
        h
    }
}

/// `h'` as its four memory words of four `u32` lanes (lane `2i` the low half of word `i`).
pub fn out_words(h: &[u64; 8]) -> [crate::lfm::word::LfmWord; 4] {
    core::array::from_fn(|w| {
        core::array::from_fn(|l| {
            let j = 4 * w + l;
            FE::from((h[j / 2] >> (32 * (j % 2))) & 0xFFFF_FFFF)
        })
    })
}

/// The tail word `(h'_lane8, h'_lane9, 0, 0)`.
pub fn tail_word(h: &[u64; 8]) -> crate::lfm::word::LfmWord {
    [
        FE::from(h[4] & 0xFFFF_FFFF),
        FE::from(h[4] >> 32),
        FE::zero(),
        FE::zero(),
    ]
}

/// The first 32 digest bytes reversed, as two words of four little-endian `u32` lanes.
pub fn reversed_words(h: &[u64; 8]) -> [crate::lfm::word::LfmWord; 2] {
    let mut bytes = digest_bytes(h, 32);
    bytes.reverse();
    core::array::from_fn(|w| {
        core::array::from_fn(|l| {
            let at = 16 * w + 4 * l;
            FE::from(u64::from(u32::from_le_bytes(
                bytes[at..at + 4].try_into().expect("4 bytes"),
            )))
        })
    })
}

/// A digest's bytes from `h'`: the first `outlen` little-endian bytes.
pub fn digest_bytes(h: &[u64; 8], outlen: usize) -> Vec<u8> {
    h.iter()
        .flat_map(|w| w.to_le_bytes())
        .take(outlen)
        .collect()
}

/// The schedule as the guest uses it, re-exported for the tests: round `r` takes `SIGMA[r % 10]`.
pub fn sigma_row(r: usize) -> &'static [usize; 16] {
    &SIGMA[r % 10]
}
