//! Check preprocessing at the WHIR table's reduced point. The commitment binds the supplied column,
//! while `check_preprocessed` verifies it is the column the program requires. Emit the BITWISE
//! closed form from [`crate::tables::bitwise::preprocessed_mle_at`] to avoid folding the full
//! table. ELF-dependent DECODE columns need a prepared opening against a pinned root.

use crate::tables::bitwise::{NUM_PRECOMPUTED_COLS, NUM_VARS};
use crate::tables::types::{FE, FEE, GoldilocksExtension};

use super::builder::{Ext, LfmBuilder};
use super::word::{LfmWord, ext_word};

/// Count emitted instructions including pooled constants, using the shape to check the emitter
/// independently.
pub const fn bitwise_preprocessed_rows() -> usize {
    let interned_one = 1; // `1`, interned once: 2^0, every (1 − b), and each accumulator's identity
    let pow2 = 15; // 2^1..2^15 by doubling; 2^0 is that constant
    let linear = 7 + 7 + 3; // X, Y, Z: one MulAdd per bit past the first
    let logic = 4 + 7 * 7; // AND/OR/XOR; bit 0 is cheaper because its weight is one
    let is_zero = 20 + 19; // eq(0, ·): a subtract per bit, a product per bit past the first
    let prefix = 15; // the halfword's running linear form
    let z_not = 4; // the four (1 − z_bit) factors, hoisted out of the sixteen indicators
    let indicators = 16 * 3; // eq(j, Z): four factors, three products
    let sll = 1 + 15 * 3; // j = 0 needs no weight and no accumulate
    let sllc_and_suffix = 3 + 13 * 4 + 2; // j = 0 is empty, j = 15 advances nothing
    interned_one
        + pow2
        + linear
        + logic
        + is_zero
        + prefix
        + z_not
        + indicators
        + sll
        + sllc_and_suffix
}

/// ★ LOCAL_BYTES' four preprocessed columns' multilinear extensions at one
/// point, emitted: `X`, `Y`, `X ∧ Y`, `X ⊕ Y` (`tables::local_bytes::cols`
/// order) over the table's 16 index bits — row `r` is the byte pair
/// `(r mod 256, r div 256)`, so `X` is the low byte's linear form, `Y` the
/// high byte's, and each logic column one product of two distinct bit
/// variables a bit. BITWISE's closed form on its byte pair, with no third
/// operand.
///
/// `point` is in [`multilinear::mle::Mle::evaluate_in`]'s order: its FIRST
/// coordinate binds index bit 15.
pub fn emit_local_bytes_preprocessed(
    b: &mut LfmBuilder,
    point: &[Ext],
) -> [Ext; crate::tables::local_bytes::NUM_PRECOMPUTED_COLS] {
    // The value-blind body's ([`kc_body::pre::emit_local_bytes_preprocessed`]); the test mutant
    // keeps the pre-port form.
    #[cfg(test)]
    if super::whir_block::local_faults::get()
        == super::whir_block::local_faults::Fault::LocalBytesXorAsOr
    {
        return legacy_emit_local_bytes_preprocessed(b, point);
    }
    kc_body::pre::emit_local_bytes_preprocessed(b, point, crate::tables::local_bytes::LOG_ROWS)
}

/// ★ JUMPDEST_STEP's four preprocessed columns' multilinear extensions at one
/// point, emitted: state, byte, next and hit (`tables::jumpdest_step`) over
/// the table's 14 index bits, row `256·state + byte`. With `s` and `b` the
/// two linear forms, `Z = Π(1 − s_k)` the extension of `state = 0`, `in =
/// (1 − b_7)·b_6·b_5` that of `0x60 ≤ byte ≤ 0x7f` and `low = Σ_{k<5} 2^k b_k`:
///
/// ```text
///   next = s − 1 + Z·(1 + in·(1 + low))      hit = Z·eq(b, 0x5b)
/// ```
///
/// Each is a sum of products of distinct variables, so each is the column's
/// one multilinear extension: on the cube, a state above 0 gives `s − 1` and
/// no hit, and state 0 gives the PUSH's width (`byte − 0x5f`) or 0, and a hit
/// at 0x5b alone.
///
/// `point` is in [`multilinear::mle::Mle::evaluate_in`]'s order: its FIRST
/// coordinate binds index bit 13.
pub fn emit_jumpdest_step_preprocessed(
    b: &mut LfmBuilder,
    point: &[Ext],
) -> [Ext; crate::tables::jumpdest_step::NUM_PRECOMPUTED_COLS] {
    const VARS: usize = JUMPDEST_STEP_VARS;
    assert_eq!(
        point.len(),
        VARS,
        "the point must have one coordinate per JUMPDEST_STEP row-index bit"
    );
    // The variable carried by index bit k: the byte's bits 0..8, the state's 8..14.
    let v: Vec<Ext> = (0..VARS).map(|k| point[VARS - 1 - k]).collect();
    let one = b.ext_const(&FEE::one());
    let mut pow2 = Vec::with_capacity(8);
    pow2.push(one);
    for i in 1..8 {
        let prev = pow2[i - 1];
        pow2.push(b.eadd(prev, prev));
    }
    let linear = |b: &mut LfmBuilder, lo: usize, len: usize| {
        let mut acc = v[lo];
        for i in 1..len {
            acc = b.emul_add(pow2[i], v[lo + i], acc);
        }
        acc
    };
    let state = linear(b, 8, 6);
    let byte = linear(b, 0, 8);
    let low = linear(b, 0, 5);
    let mut zero = b.esub(one, v[8]);
    for &bit in &v[9..VARS] {
        let not = b.esub(one, bit);
        zero = b.emul(zero, not);
    }
    let not7 = b.esub(one, v[7]);
    let push = b.emul(not7, v[6]);
    let push = b.emul(push, v[5]);
    let width = b.eadd(low, one);
    let width = b.emul_add(push, width, one);
    let next = b.emul_add(zero, width, state);
    let next = b.esub(next, one);
    let mut hit = zero;
    for (k, &bit) in v.iter().enumerate().take(8) {
        let factor = if (crate::tables::jumpdest_step::JUMPDEST >> k) & 1 == 1 {
            bit
        } else {
            b.esub(one, bit)
        };
        hit = b.emul(hit, factor);
    }
    [state, byte, next, hit]
}

/// JUMPDEST_STEP's index bits: `2^14` rows.
pub const JUMPDEST_STEP_VARS: usize = 14;
const _: () = assert!(1 << JUMPDEST_STEP_VARS == crate::tables::jumpdest_step::NUM_ROWS);

/// The host's closed form of [`emit_jumpdest_step_preprocessed`], for the
/// differential against the columns' own extensions.
#[cfg(test)]
pub fn jumpdest_step_preprocessed_at(point: &[FEE]) -> [FEE; 4] {
    const VARS: usize = JUMPDEST_STEP_VARS;
    assert_eq!(point.len(), VARS);
    let v: Vec<FEE> = (0..VARS).map(|k| point[VARS - 1 - k]).collect();
    let one = FEE::one();
    let linear = |lo: usize, len: usize| {
        (0..len).fold(FEE::zero(), |acc, i| {
            &acc + &(&v[lo + i] * &FEE::from(1u64 << i))
        })
    };
    let (state, byte, low) = (linear(8, 6), linear(0, 8), linear(0, 5));
    let zero = (8..VARS).fold(one, |acc, k| &acc * &(&one - &v[k]));
    let push = &(&(&one - &v[7]) * &v[6]) * &v[5];
    let next = &(&state - &one) + &(&zero * &(&one + &(&push * &(&one + &low))));
    let hit = (0..8).fold(zero, |acc, k| {
        let bit = (crate::tables::jumpdest_step::JUMPDEST >> k) & 1 == 1;
        &acc * &(if bit { v[k] } else { &one - &v[k] })
    });
    [state, byte, next, hit]
}

/// Evaluate all eleven BITWISE columns at the reduced point. The first point coordinate is most
/// significant in [`multilinear::mle::Mle::evaluate_in`], so index bit `i` reads coordinate
/// `NUM_VARS − 1 − i`.
pub fn emit_bitwise_preprocessed(b: &mut LfmBuilder, point: &[Ext]) -> [Ext; NUM_PRECOMPUTED_COLS] {
    assert_eq!(
        point.len(),
        NUM_VARS,
        "the point must have one coordinate per BITWISE row-index bit"
    );
    // The variable carried by index bit k.
    let v: Vec<Ext> = (0..NUM_VARS).map(|k| point[NUM_VARS - 1 - k]).collect();
    let one = b.ext_const(&FEE::one());

    // Powers of two by doubling. 2^0 is the constant itself, so a weight of one
    // multiplies nothing.
    let mut pow2 = Vec::with_capacity(16);
    pow2.push(one);
    for i in 1..16 {
        let prev = pow2[i - 1];
        pow2.push(b.eadd(prev, prev));
    }

    // X, Y, Z: linear forms over disjoint bit ranges, accumulated from the
    // lowest bit so the first term needs no weight.
    let mut linear = [one; 3];
    for (slot, (lo, len)) in [(0usize, 8usize), (8, 8), (16, 4)].into_iter().enumerate() {
        let mut acc = v[lo];
        for i in 1..len {
            acc = b.emul_add(pow2[i], v[lo + i], acc);
        }
        linear[slot] = acc;
    }
    let [x, y, z] = linear;

    // AND, OR, XOR: one product of two DISTINCT variables per bit, so each is
    // degree one in each of them.
    let mut and = one;
    let mut or = one;
    let mut xor = one;
    for i in 0..8 {
        let (a, c) = (v[i], v[8 + i]);
        let ab = b.emul(a, c);
        let sum = b.eadd(a, c);
        let or_bit = b.esub(sum, ab);
        let xor_bit = b.esub(or_bit, ab);
        if i == 0 {
            // Weight one: the accumulators start at the bit itself.
            and = ab;
            or = or_bit;
            xor = xor_bit;
        } else {
            and = b.emul_add(pow2[i], ab, and);
            or = b.emul_add(pow2[i], or_bit, or);
            xor = b.emul_add(pow2[i], xor_bit, xor);
        }
    }

    // Bit 7 of X, and bit 15 of X + 256·Y, which is bit 7 of Y.
    let msb8 = v[7];
    let msb16 = v[15];

    // ZERO is eq(0, ·): the product over every bit of (1 − b).
    let mut is_zero = one;
    for (k, vk) in v.iter().enumerate().take(NUM_VARS) {
        let term = b.esub(one, *vk);
        is_zero = if k == 0 { term } else { b.emul(is_zero, term) };
    }

    // Halfword bit i is index bit i for i < 16, so one prefix sweep serves both
    // shifts: prefix[m] = Σ_{i ≤ m} 2^i · bit(i).
    let mut prefix = Vec::with_capacity(16);
    let mut running = v[0];
    prefix.push(running);
    for i in 1..16 {
        running = b.emul_add(pow2[i], v[i], running);
        prefix.push(running);
    }

    // The four complements, hoisted: sixteen indicators share them.
    let z_not: Vec<Ext> = (0..4).map(|k| b.esub(one, v[16 + k])).collect();

    let mut sll = one;
    let mut sllc = one;
    // `suffix` holds halfword >> (16 − j) on entry to iteration j, advanced by
    // suffix_{j+1} = 2·suffix_j + bit(15 − j). It is zero at j = 0, which is
    // why SLLC starts one iteration later than SLL.
    let mut suffix = one;
    for j in 0..16usize {
        // eq(j, the four Z bits): four factors, and the first needs no product.
        let mut indicator = one;
        for k in 0..4 {
            let factor = if (j >> k) & 1 == 1 {
                v[16 + k]
            } else {
                z_not[k]
            };
            indicator = if k == 0 {
                factor
            } else {
                b.emul(indicator, factor)
            };
        }
        // (halfword << j) mod 2^16 keeps bits 0 ..= 15 − j at weight 2^(i + j).
        let shifted = if j == 0 {
            prefix[15]
        } else {
            b.emul(prefix[15 - j], pow2[j])
        };
        let term = b.emul(indicator, shifted);
        sll = if j == 0 { term } else { b.eadd(sll, term) };

        if j > 0 {
            let carried = b.emul(indicator, suffix);
            sllc = if j == 1 {
                carried
            } else {
                b.eadd(sllc, carried)
            };
        }
        // The last advance would feed nothing.
        if j < 15 {
            suffix = if j == 0 {
                v[15]
            } else {
                let doubled = b.eadd(suffix, suffix);
                b.eadd(doubled, v[15 - j])
            };
        }
    }

    [x, y, z, and, or, xor, msb8, msb16, is_zero, sll, sllc]
}

// =============================================================================
// The preprocessed columns NO closed form covers
// =============================================================================

/// Cap [`emit_const_mle_at`] because it costs `O(2^n)` per dense column. Large BITWISE and DECODE
/// columns use the closed form and prepared opening respectively.
pub const MAX_CONST_MLE_VARS: usize = 12;

/// INSTRUCTIONS the shared `eq(point, ·)` table costs over `num_vars`
/// variables.
///
/// Level 0 is ONE `Sub`: its two entries are `1 − p_0` and the wire `p_0`
/// itself, because the parent is the interned one and multiplying by it emits
/// nothing. Every later level turns each of its `2^i` entries into two — one
/// `Mul` by `p_i` for the set bit and one `Sub` taking the complement from the
/// parent — so level `i` costs `2^{i + 1}` and the tail sums to `2^n⁺¹ − 4`.
///
/// The interned `1` is not counted here: it is an `LFM_CONST` shared with every
/// other leg of the program, and this form counts operation rows.
pub const fn eq_table_rows(num_vars: usize) -> usize {
    if num_vars == 0 {
        // `eq` over no variables is the interned one, and nothing is emitted.
        return 0;
    }
    1 + (1usize << (num_vars + 1)) - 4
}

/// One extension multiply or multiply-add per nonzero coefficient, including one. An all-zero
/// column reuses the pooled zero.
pub fn const_column_rows(column: &[FE]) -> usize {
    column.iter().filter(|value| **value != FE::zero()).count()
}

/// Build one `eq` table for the reduced point shared by all columns, then fold each column against
/// it.
pub fn const_mle_rows(columns: &[&[FE]], num_vars: usize) -> usize {
    eq_table_rows(num_vars)
        + columns
            .iter()
            .map(|column| const_column_rows(column))
            .sum::<usize>()
}

/// Return distinct constants for union into the program pool: one, nonzero coefficients embedded
/// into the extension and zero if a column is all zero.
pub fn const_mle_constants(columns: &[&[FE]]) -> Vec<LfmWord> {
    let mut words: Vec<LfmWord> = vec![ext_word(&FEE::one())];
    for column in columns {
        if column.iter().all(|value| *value == FE::zero()) {
            let zero = ext_word(&FEE::zero());
            if !words.contains(&zero) {
                words.push(zero);
            }
        }
        for value in column.iter() {
            if *value == FE::zero() {
                continue;
            }
            let word = ext_word(&value.to_extension::<GoldilocksExtension>());
            if !words.contains(&word) {
                words.push(word);
            }
        }
    }
    words
}

/// Evaluate each constant column still owed after the prepared opening. Compare at the table's own
/// reduced point to discharge `check_preprocessed`.
pub fn emit_const_mle_at(b: &mut LfmBuilder, columns: &[&[FE]], point: &[Ext]) -> Vec<Ext> {
    let num_vars = point.len();
    assert!(
        num_vars <= MAX_CONST_MLE_VARS,
        "a preprocessed column at {num_vars} variables costs 2^{num_vars} rows a column; \
         it needs a closed form or a prepared opening, not this route"
    );
    let height = 1usize << num_vars;
    for column in columns {
        assert_eq!(
            column.len(),
            height,
            "a preprocessed column must have one entry per row of its table"
        );
    }

    let one = b.ext_const(&FEE::one());
    // `eq[j] = Π_i (p_i if bit i of j else 1 − p_i)`, doubled with `point[0]`
    // most significant. Level 0's parent is the interned one, so its set half is
    // the wire itself and only its clear half is emitted.
    let mut eq: Vec<Ext> = vec![one];
    for (level, &p) in point.iter().enumerate() {
        let mut next: Vec<Ext> = Vec::with_capacity(eq.len() * 2);
        for &parent in &eq {
            let set = if level == 0 { p } else { b.emul(parent, p) };
            let clear = if level == 0 {
                b.esub(one, p)
            } else {
                b.esub(parent, set)
            };
            next.push(clear);
            next.push(set);
        }
        eq = next;
    }
    debug_assert_eq!(eq.len(), height);

    columns
        .iter()
        .map(|column| {
            let mut acc: Option<Ext> = None;
            for (row, value) in column.iter().enumerate() {
                if *value == FE::zero() {
                    continue;
                }
                let coefficient = b.ext_const(&value.to_extension::<GoldilocksExtension>());
                acc = Some(match acc {
                    None => b.emul(coefficient, eq[row]),
                    Some(running) => b.emul_add(coefficient, eq[row], running),
                });
            }
            acc.unwrap_or_else(|| b.ext_const(&FEE::zero()))
        })
        .collect()
}

// =============================================================================
// The OFFSET ramp — the cross-epoch proof's page tables
// =============================================================================

/// ★ THE IDENTITY RAMP'S MULTILINEAR EXTENSION, IN CLOSED FORM.
///
/// `page::offset_column()` is `(0..DEFAULT_PAGE_SIZE).map(FE::from)` — the row
/// index itself — and it is the preprocessed column every page table carries
/// (OFFSET alone on a private-input page, OFFSET and INIT on any other). Its
/// extension is the one multilinear
/// polynomial with a one-line answer:
///
/// ```text
///   MLE(r) = Σ_i i · eq(r, i) = Σ_k 2^k · r_k
/// ```
///
/// because `Σ_i bit_k(i) · eq(r, i)` marginalises to `r_k`. So a `2^18` fold per
/// page becomes `num_vars − 1` rows, and the cross-epoch proof's thirty-five
/// page tables cost about six hundred rows between them instead of nine million.
///
/// ⚠ THE BIT ORDER IS THE WHOLE CORRECTNESS OF THIS, and it is taken from
/// [`emit_bitwise_preprocessed`] rather than assumed: index bit `k` is carried
/// by `point[num_vars − 1 − k]`, so `point[0]` is the HIGH bit. Horner from
/// `point[0]` therefore accumulates the right weights, and the gate against
/// `Mle::evaluate_in` over the real column is what says so — a reversed
/// convention is a different number at every point but the symmetric ones.
pub fn emit_offset_ramp(b: &mut LfmBuilder, point: &[Ext]) -> Ext {
    kc_body::pre::emit_offset_ramp(b, point)
}

/// INSTRUCTIONS [`emit_offset_ramp`] emits, CONST-FREE.
///
/// One `MulAdd` per coordinate after the first; the leading coordinate is a
/// wire the caller already holds, so it costs nothing.
pub const fn offset_ramp_rows(num_vars: usize) -> usize {
    num_vars.saturating_sub(1)
}

/// The ramp shares one interned constant across the program's pages.
pub fn offset_ramp_constants() -> Vec<LfmWord> {
    vec![ext_word(&FEE::from(2u64))]
}

/// The CPU timestamp column is `4·(i + 1)`. Its MLE is four times the offset ramp plus four. The
/// per-table timestamp base belongs to the AIR bus expressions.
pub fn emit_timestamp_ramp(b: &mut LfmBuilder, point: &[Ext]) -> Ext {
    kc_body::pre::emit_timestamp_ramp(b, point, crate::tables::cpu::TIMESTAMP_STRIDE)
}

/// INSTRUCTIONS [`emit_timestamp_ramp`] emits, CONST-FREE: the ramp's and one
/// `MulAdd`.
pub const fn timestamp_ramp_rows(num_vars: usize) -> usize {
    offset_ramp_rows(num_vars) + 1
}

/// The constants [`emit_timestamp_ramp`] interns: the ramp's `2` and the stride.
pub fn timestamp_ramp_constants() -> Vec<LfmWord> {
    vec![
        ext_word(&FEE::from(2u64)),
        ext_word(&FEE::from(crate::tables::cpu::TIMESTAMP_STRIDE)),
    ]
}

/// The host's closed form of [`emit_timestamp_ramp`], for the differential.
pub fn timestamp_ramp_at(point: &[FEE]) -> FEE {
    let stride = FEE::from(crate::tables::cpu::TIMESTAMP_STRIDE);
    &offset_ramp_at(point) * &stride + &stride
}

/// Keep this host closed form and the comparison against `Mle::evaluate_in` over the real column so
/// the differential can catch a shared derivation error.
pub fn offset_ramp_at(point: &[FEE]) -> FEE {
    assert!(!point.is_empty(), "a ramp needs at least one variable");
    let two = FEE::from(2u64);
    let mut acc = point[0];
    for coordinate in &point[1..] {
        acc = &acc * &two + coordinate;
    }
    acc
}

// =============================================================================
// The SPARSE route — the cross-epoch proof's page INIT columns
// =============================================================================

/// Evaluate each page's INIT column over its nonzero genesis entries. The cross-epoch host
/// transcript carries no prepared roots for INIT, and each page has its own reduced point. A new
/// prepared root would change the transcript and proof format.
///
/// ```text
///   MLE(r) = Σ_i v_i · eq(r, i) = Σ_{i : v_i ≠ 0} v_i · eq(r, i)
/// ```
///
/// A nonzero entry costs `num_vars` rows. The cap limits this straight-line work. Match
/// [`emit_const_mle_at`]'s bit order: index bit `k` uses `point[num_vars − 1 − k]`. Reversing
/// coordinates changes the checked value.
///
/// Returns one value per column in order.
///
/// # Panics
///
/// If a column length differs from `2^num_vars` or the number of surviving entries exceeds
/// [`MAX_SPARSE_INIT_ENTRIES`].
pub fn emit_sparse_mle_at(b: &mut LfmBuilder, columns: &[&[FE]], point: &[Ext]) -> Vec<Ext> {
    let num_vars = point.len();
    let height = 1usize << num_vars;
    for column in columns {
        assert_eq!(
            column.len(),
            height,
            "a preprocessed column must have one entry per row of its table"
        );
    }
    let entries = sparse_entries(columns);
    assert!(
        entries <= MAX_SPARSE_INIT_ENTRIES,
        "these preprocessed columns carry {entries} nonzero entries, which this leg \
         emits {} rows for; the cap is {MAX_SPARSE_INIT_ENTRIES} entries. A column this \
         dense has no closed form here, and the prepared genesis opening is the route \
         it belongs on. ⛔ THE ROUTING RULE SHOULD ALREADY HAVE TAKEN IT: \
         `genesis::genesis_stack_plan` leaves a genesis page sparse only up to \
         {} entries at this height when the run stands at the block's bracket ({} \
         stacked variables; a run with fewer genesis pages is charged less and leaves \
         a slightly sparser page), so a column arriving here this dense is not a page \
         that needs a bigger cap. \
         It is that rule and this one having drifted apart, and neither can be fixed \
         without the other; \
         `whir_chain_tests::every_page_the_threshold_leaves_sparse_is_one_the_sparse_leg_will_emit` \
         is the assertion that they overlap",
        entries * num_vars,
        crate::genesis::densest_sparse_entries(num_vars, crate::genesis::BLOCK_STACK_VARS),
        crate::genesis::BLOCK_STACK_VARS,
    );

    let one = b.ext_const(&FEE::one());
    // The complements, hoisted: every entry's `eq` reads from these, and a
    // column with a hundred entries would otherwise pay for them a hundred
    // times. Emitted for every variable rather than for the ones some entry
    // happens to clear, so the count is a function of the SHAPE and not of the
    // data — which is what lets `sparse_mle_rows` be evaluated before the
    // program is built.
    let complements: Vec<Ext> = point.iter().map(|&p| b.esub(one, p)).collect();

    columns
        .iter()
        .map(|column| {
            let mut acc: Option<Ext> = None;
            for (row, value) in column.iter().enumerate() {
                if *value == FE::zero() {
                    continue;
                }
                // `point[level]` carries index bit `num_vars − 1 − level`.
                let mut eq: Option<Ext> = None;
                for (level, &p) in point.iter().enumerate() {
                    let factor = if (row >> (num_vars - 1 - level)) & 1 == 1 {
                        p
                    } else {
                        complements[level]
                    };
                    eq = Some(match eq {
                        None => factor,
                        Some(running) => b.emul(running, factor),
                    });
                }
                let eq = eq.expect("a point with at least one variable");
                // Freeze the genesis byte from the ELF into program text. The attestation must bind
                // it to the ELF digest and the correct page base; this evaluator only checks the
                // resulting column claim.
                let coefficient = b.ext_const(&value.to_extension::<GoldilocksExtension>());
                acc = Some(match acc {
                    None => b.emul(coefficient, eq),
                    Some(running) => b.emul_add(coefficient, eq, running),
                });
            }
            // ⛔ An all-zero column IS the interned zero, and it is the common
            // case: every stack, heap and BSS page's genesis is zero to the last
            // byte. The leg emits no operation for it at all.
            acc.unwrap_or_else(|| b.ext_const(&FEE::zero()))
        })
        .collect()
}

/// Refuse above this sparse-entry cap. The work is `O(entries × num_vars)` and a dense page can
/// dominate the verifier program.
pub const MAX_SPARSE_INIT_ENTRIES: usize = 60_000;

/// Surviving entries across a set of columns: what the leg's cost is linear in.
///
/// Named rather than spelled inline at the three places that need it — the
/// emitter's cap, the row form and the constant pool — because a count that is
/// re-spelled is a count that can disagree with itself.
pub fn sparse_entries(columns: &[&[FE]]) -> usize {
    columns.iter().map(|column| const_column_rows(column)).sum()
}

/// Count operation rows only: one complement per variable, then `num_vars` rows per nonzero entry.
/// All-zero columns skip the entry fold.
pub fn sparse_mle_rows(columns: &[&[FE]], num_vars: usize) -> usize {
    num_vars + sparse_entries(columns) * num_vars
}

/// The `LFM_CONST` words [`emit_sparse_mle_at`] interns, deduplicated and BY
/// VALUE, so a caller can union them into the one pool its program has.
///
/// The same three kinds [`const_mle_constants`] names — the shared `one` the
/// complements subtract from, each DISTINCT surviving coefficient, and
/// `FEE::zero()` for a column that is entirely zero and therefore IS that
/// constant.
///
/// ⚠ A page's genesis is BYTES, so the distinct coefficients number at most 255
/// however many entries survive; a form that charged one constant per entry
/// would over-count a real page by orders of magnitude.
pub fn sparse_mle_constants(columns: &[&[FE]]) -> Vec<LfmWord> {
    let mut words: Vec<LfmWord> = vec![ext_word(&FEE::one())];
    for column in columns {
        if column.iter().all(|value| *value == FE::zero()) {
            let zero = ext_word(&FEE::zero());
            if !words.contains(&zero) {
                words.push(zero);
            }
        }
        for value in column.iter() {
            if *value == FE::zero() {
                continue;
            }
            let word = ext_word(&value.to_extension::<GoldilocksExtension>());
            if !words.contains(&word) {
                words.push(word);
            }
        }
    }
    words
}

/// Keep the sparse closed form and the full MLE differential independent so a shared error does not
/// mask a mismatch.
pub fn sparse_mle_at(column: &[FE], point: &[FEE]) -> FEE {
    let num_vars = point.len();
    assert_eq!(
        column.len(),
        1usize << num_vars,
        "a column must have one entry per row of its table"
    );
    let one = FEE::one();
    let mut acc = FEE::zero();
    for (row, value) in column.iter().enumerate() {
        if *value == FE::zero() {
            continue;
        }
        let mut eq = one;
        for (level, p) in point.iter().enumerate() {
            let factor = if (row >> (num_vars - 1 - level)) & 1 == 1 {
                *p
            } else {
                &one - p
            };
            eq = &eq * &factor;
        }
        acc = &acc + &(&eq * &value.to_extension::<GoldilocksExtension>());
    }
    acc
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_local_bytes_preprocessed(
    b: &mut LfmBuilder,
    point: &[Ext],
) -> [Ext; crate::tables::local_bytes::NUM_PRECOMPUTED_COLS] {
    use crate::tables::local_bytes::LOG_ROWS;
    assert_eq!(
        point.len(),
        LOG_ROWS,
        "the point must have one coordinate per LOCAL_BYTES row-index bit"
    );
    // The variable carried by index bit k.
    let v: Vec<Ext> = (0..LOG_ROWS).map(|k| point[LOG_ROWS - 1 - k]).collect();
    let one = b.ext_const(&FEE::one());
    let mut pow2 = Vec::with_capacity(8);
    pow2.push(one);
    for i in 1..8 {
        let prev = pow2[i - 1];
        pow2.push(b.eadd(prev, prev));
    }
    let mut linear = [one; 2];
    for (slot, lo) in [0usize, 8].into_iter().enumerate() {
        let mut acc = v[lo];
        for i in 1..8 {
            acc = b.emul_add(pow2[i], v[lo + i], acc);
        }
        linear[slot] = acc;
    }
    let [x, y] = linear;
    let mut and = one;
    let mut xor = one;
    for i in 0..8 {
        let (a, c) = (v[i], v[8 + i]);
        let ab = b.emul(a, c);
        let sum = b.eadd(a, c);
        let or_bit = b.esub(sum, ab);
        let xor_bit = b.esub(or_bit, ab);
        if i == 0 {
            and = ab;
            xor = xor_bit;
        } else {
            and = b.emul_add(pow2[i], ab, and);
            xor = b.emul_add(pow2[i], xor_bit, xor);
        }
    }
    #[cfg(test)]
    if super::whir_block::local_faults::get()
        == super::whir_block::local_faults::Fault::LocalBytesXorAsOr
    {
        // A mutant closed form: OR's column in XOR's place.
        let mut or = one;
        for i in 0..8 {
            let (a, c) = (v[i], v[8 + i]);
            let ab = b.emul(a, c);
            let sum = b.eadd(a, c);
            let or_bit = b.esub(sum, ab);
            or = if i == 0 {
                or_bit
            } else {
                b.emul_add(pow2[i], or_bit, or)
            };
        }
        return [x, y, and, or];
    }
    [x, y, and, xor]
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_offset_ramp(b: &mut LfmBuilder, point: &[Ext]) -> Ext {
    assert!(
        !point.is_empty(),
        "a ramp over 2^0 rows is the constant zero, and no page is that shape"
    );
    let two = b.ext_const(&FEE::from(2u64));
    // `point[0]` carries 2^(n-1); each step doubles what is held and adds the
    // next coordinate, so the last one lands at 2^0.
    let mut acc = point[0];
    for coordinate in &point[1..] {
        acc = b.emul_add(two, acc, *coordinate);
    }
    acc
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_timestamp_ramp(b: &mut LfmBuilder, point: &[Ext]) -> Ext {
    let ramp = legacy_emit_offset_ramp(b, point);
    let stride = b.ext_const(&FEE::from(crate::tables::cpu::TIMESTAMP_STRIDE));
    b.emul_add(stride, ramp, stride)
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;
    use crate::tables::types::{FE, GoldilocksExtension};

    /// The ported closed forms are the pre-port ones instruction for instruction.
    #[test]
    fn ported_preprocessed_emitters_match_the_legacy_ones() {
        let fee = |x: u64| FE::from(x).to_extension::<GoldilocksExtension>();
        for uniform in [false, true] {
            let run = |legacy: bool| {
                let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                let n = crate::tables::local_bytes::LOG_ROWS;
                let v: Vec<Ext> = (0..n as u64).map(|i| b.ext_lit(&fee(100 + i))).collect();
                for k in [1usize, 2, 5] {
                    let _ = if legacy {
                        (
                            legacy_emit_offset_ramp(&mut b, &v[..k]),
                            legacy_emit_timestamp_ramp(&mut b, &v[..k]),
                        )
                    } else {
                        (
                            emit_offset_ramp(&mut b, &v[..k]),
                            emit_timestamp_ramp(&mut b, &v[..k]),
                        )
                    };
                }
                let _ = if legacy {
                    legacy_emit_local_bytes_preprocessed(&mut b, &v)
                } else {
                    emit_local_bytes_preprocessed(&mut b, &v)
                };
                format!("{:?}", b.instrs())
            };
            assert_eq!(run(true), run(false), "uniform {uniform}");
        }
    }
}
