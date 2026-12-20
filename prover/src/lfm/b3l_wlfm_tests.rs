//! Laptop gates for the lean BLAKE3 tables inside a W-LFM proof
//! ([`super::b3l_tables`]): a program's `B3l` compressions proved on the real
//! `LfmMem` bus, and one named refusal per way such a proof could fail to bind
//! its compressions.

use crate::tables::types::FE;

use super::b3l_tables::B3lShape;
use super::blake3_lean::{head, round};
use super::builder::{B3Block, B3Cv, Cell, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::executor::execute;
use super::hash::HasherKind;
use super::layout::b3l as l;
use super::wlfm::execute_and_fill;
use super::word::LfmWord;

const HASHER: HasherKind = HasherKind::Poseidon1W16;

/// The four words of `u32` lanes a 64-byte block packs into.
fn lane_words(b: &mut LfmBuilder, block: &[u8; 64]) -> [Cell; 4] {
    core::array::from_fn(|w| {
        let lanes: LfmWord = core::array::from_fn(|k| {
            let i = 16 * w + 4 * k;
            FE::from(u64::from(u32::from_le_bytes([
                block[i],
                block[i + 1],
                block[i + 2],
                block[i + 3],
            ])))
        });
        b.digest_const(lanes).as_cell()
    })
}

/// A program that hashes as the in-guest verifier will: a three-block
/// `Blake3Std` chain over lane blocks, a joint leaf of three felt blocks from
/// its midstate, a parent over the two digests with its reversed digest, and
/// every digest published. `flags_last` is the parent's flags: a forged twin
/// changes it and keeps every table's height.
pub(super) fn program(flags_last: u8) -> LfmProgram {
    program_in(LfmBuilder::new(), flags_last)
}

fn program_in(mut b: LfmBuilder, flags_last: u8) -> LfmProgram {
    use crypto::hash::blake3::chain::{block_flags, block_len_of, num_blocks};
    // 1. Blake3Std over 150 bytes: three blocks, the last partial.
    let msg: Vec<u8> = (0..150u32).map(|i| (i * 7 + 3) as u8).collect();
    let n = num_blocks(msg.len());
    let mut cv = B3Cv::Iv;
    let mut chain = None;
    for i in 0..n {
        let mut block = [0u8; 64];
        let end = ((i + 1) * 64).min(msg.len());
        block[..end - i * 64].copy_from_slice(&msg[i * 64..end]);
        let words = lane_words(&mut b, &block);
        let d = b.b3_compress(
            cv,
            B3Block::Lanes(words),
            block_len_of(i, msg.len()) as u8,
            block_flags(i, n) as u8,
        );
        cv = B3Cv::Words(d);
        chain = Some(d);
    }
    let chain = chain.expect("three blocks");
    // 2. A joint leaf of three polynomials' blocks of eight felts.
    let mid = crypto::merkle_tree::backends::blake3_joint::joint_leaf_midstate(3, 8, 8);
    let mid_words: [Cell; 2] = core::array::from_fn(|w| {
        let lanes: LfmWord = core::array::from_fn(|k| FE::from(u64::from(mid[4 * w + k])));
        b.digest_const(lanes).as_cell()
    });
    let len = crypto::merkle_tree::backends::blake3_joint::JOINT_LEAF_PREFIX_LEN + 3 * 8 * 8;
    let total = num_blocks(len);
    let mut cv = B3Cv::Words(mid_words);
    let mut leaf = None;
    for i in 1..total {
        let felts: [Cell; 2] = core::array::from_fn(|w| {
            let v: LfmWord =
                core::array::from_fn(|k| FE::from((i as u64) << 40 | (w as u64) << 8 | k as u64));
            b.digest_const(v).as_cell()
        });
        let d = b.b3_compress(
            cv,
            B3Block::Felts(felts),
            block_len_of(i, len) as u8,
            block_flags(i, total) as u8,
        );
        cv = B3Cv::Words(d);
        leaf = Some(d);
    }
    let leaf = leaf.expect("three blocks");
    // 3. The parent of the two, with its reversed digest.
    let (parent, rev) = b.b3_compress_rev(
        B3Cv::Iv,
        B3Block::Lanes([chain[0], chain[1], leaf[0], leaf[1]]),
        64,
        flags_last,
    );
    for c in chain.iter().chain(&leaf).chain(&parent).chain(&rev) {
        b.public(*c);
    }
    compile(b.finish())
}

pub(super) fn honest() -> LfmProgram {
    program(crypto::hash::blake3::chain::FLAGS_ONE_BLOCK as u8)
}

/// [`honest`] with address 0 kept as the sink, as a level bound to a statement needs it.
pub(super) fn honest_with_the_sink() -> LfmProgram {
    program_in(
        LfmBuilder::new().with_witness_mult(),
        crypto::hash::blake3::chain::FLAGS_ONE_BLOCK as u8,
    )
}

/// The head's instruction group in the trace is the program's, column for
/// column, and the round rows carry `(1, k + 1, r)`.
#[test]
fn the_lean_prefixes_are_the_programs() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let program = honest();
    let mut filled = execute_and_fill(&program, &[], HASHER).expect("executes");
    let t = filled.b3l_mut().expect("lean tables");
    let g = &program.groups.b3l;
    for k in 0..g.real_rows {
        for c in 0..l::PREP_WIDTH {
            assert_eq!(t.heads[0].get(k, c), *g.at(k, c), "head row {k} column {c}");
        }
    }
    for i in 0..l::ROUNDS * g.real_rows {
        let (chunk, r) = t.round_at(i).expect("a round row");
        let at = |c| chunk.get(r, c);
        assert_eq!(at(round::MU), FE::one());
        assert_eq!(at(round::TAG), FE::from(l::tag_for_row(i / l::ROUNDS)));
        assert_eq!(at(round::RND), FE::from((i % l::ROUNDS) as u64));
    }
    let _ = head::NUM_COLUMNS;
}

// =============================================================================
// The BLAKE3 family
// =============================================================================

/// The production fill (straight into narrow columns, blocks in parallel) is
/// the wide fill column for column, over a program whose rounds straddle
/// chunks and blocks, with lane and felt blocks, IV and chained rows.
#[test]
fn the_direct_narrow_fill_is_the_wide_fill() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::b3l_tables::{B3lHold, build_b3l_traces_held};
    // 700 compressions: 4,900 round rows, two round chunks under the tail
    // rule (2^12, then the 804 left folded into 2^10).
    let mut b = LfmBuilder::new();
    let mut cv = B3Cv::Iv;
    for i in 0..700u64 {
        let w: [Cell; 4] = core::array::from_fn(|j| {
            let lanes: LfmWord = core::array::from_fn(|k| {
                FE::from((i * 31 + j as u64 * 7 + k as u64) & 0xFFFF_FFFF)
            });
            b.digest_const(lanes).as_cell()
        });
        let block = if i % 3 == 0 {
            B3Block::Felts([w[0], w[1]])
        } else {
            B3Block::Lanes(w)
        };
        let d = if i % 5 == 0 {
            b.b3_compress_rev(cv, block, 64, (i % 16) as u8).0
        } else {
            b.b3_compress(cv, block, (i % 65) as u8, (i % 16) as u8)
        };
        cv = if i % 7 == 0 { B3Cv::Iv } else { B3Cv::Words(d) };
        if i == 699 {
            b.public(d[0]);
        }
    }
    let program = compile(b.finish());
    super::validator::validate(&program).expect("admissible");
    let exec = execute(&program, &[]).expect("executes");
    let wide = build_b3l_traces_held(&program, &exec.records.b3l, B3lHold::Wide).expect("tables");
    let narrow =
        build_b3l_traces_held(&program, &exec.records.b3l, B3lHold::Narrow).expect("tables");
    let records =
        build_b3l_traces_held(&program, &exec.records.b3l, B3lHold::Records).expect("tables");
    assert!(
        records.rounds.iter().all(|t| t.is_records()),
        "round chunks as records"
    );
    for (t, (n, r)) in narrow.rounds.iter().zip(&records.rounds).enumerate() {
        assert_eq!(
            (n.rows(), n.cols()),
            (r.rows(), r.cols()),
            "round chunk {t} shape"
        );
        for c in 0..n.cols() {
            assert_eq!(n.column(c), r.column(c), "round chunk {t} column {c}");
        }
    }
    for (t, (n, r)) in narrow.heads.iter().zip(&records.heads).enumerate() {
        for c in 0..n.cols() {
            assert_eq!(n.column(c), r.column(c), "head chunk {t} column {c}");
        }
    }
    for c in 0..narrow.table.cols() {
        assert_eq!(
            narrow.table.column(c),
            records.table.column(c),
            "byte table column {c}"
        );
    }
    assert!(wide.rounds.len() > 1, "several round chunks");
    let pairs = wide
        .rounds
        .iter()
        .zip(&narrow.rounds)
        .chain(wide.heads.iter().zip(&narrow.heads))
        .chain(core::iter::once((&wide.table, &narrow.table)));
    for (t, (w, n)) in pairs.enumerate() {
        assert!(
            matches!(n, super::b3l_tables::HeldTable::Narrow(_)),
            "table {t} narrow"
        );
        assert_eq!(
            (w.rows(), w.cols()),
            (n.rows(), n.cols()),
            "table {t} shape"
        );
        for c in 0..w.cols() {
            assert_eq!(w.column(c), n.column(c), "table {t} column {c}");
        }
    }
}

/// ★ The one lean cut (`B3lShape::cut`) is every family's: the rule at the
/// family's cap (2^19 for the rounds and heads, 2^22 for the rest) and the
/// format's tail log, over counts on both sides of every boundary; and the
/// shapes `of` and `of_program` are its chunks, family by family.
#[test]
fn every_lean_family_is_cut_by_the_one_function() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::b3l_tables::{CHUNK_LOG, LeanFamily, MIN_CHUNK_LOG, MUX_CHUNK_LOG, TAIL_LOG};
    use super::blake3_lean::chunk_rows_tail;
    for family in LeanFamily::ALL {
        let cap = match family {
            LeanFamily::Rounds | LeanFamily::Heads => CHUNK_LOG,
            _ => MUX_CHUNK_LOG,
        };
        assert_eq!(family.chunk_log(), cap, "BLAKE3: its cap");
        for rows in [
            0usize,
            1,
            8,
            9,
            2_049,
            4_095,
            4_096,
            4_097,
            6_148,
            1 << 19,
            (1 << 19) + 3,
        ]
        .into_iter()
        .chain([(1 << 22) + 5, (3 << 22) + 4_097])
        {
            assert_eq!(
                B3lShape::cut(family, rows),
                chunk_rows_tail(rows, cap, MIN_CHUNK_LOG, TAIL_LOG),
                "BLAKE3, {rows} rows"
            );
        }
    }
    let program = padded_tails();
    let g = &program.groups;
    let shape = B3lShape::of_program(&program);
    let n = g.b3l.real_rows;
    assert_eq!(shape.rounds, B3lShape::cut(LeanFamily::Rounds, 7 * n));
    assert_eq!(shape.heads, B3lShape::cut(LeanFamily::Heads, n));
    assert_eq!(
        shape.muxes,
        B3lShape::cut(LeanFamily::Muxes, g.mux.real_rows)
    );
    assert_eq!(shape.caps, B3lShape::cut(LeanFamily::Caps, g.cap.real_rows));
    assert_eq!(
        shape.cap_reads,
        B3lShape::cut(LeanFamily::CapReads, g.cap_read.real_rows)
    );
    assert_eq!(B3lShape::of(n).rounds, shape.rounds);
}

// =============================================================================
// Cut chips
// =============================================================================

// =============================================================================
// Chips packed narrow
// =============================================================================

/// The chips' narrow pack is `NarrowColumns`' own of the same rows, the rows
/// past the trace zero, over words of every width.
#[test]
fn the_chips_narrow_pack_is_the_row_major_pack() {
    use super::wlfm::pack_rows_narrow;
    let width = 5;
    let real = 9_000; // past two of the pack's row blocks
    let rows = 1 << 14;
    let words: Vec<u64> = (0..real * width)
        .map(|i| {
            let (r, c) = ((i / width) as u64, i % width);
            match c {
                0 => r & 0xff,
                1 => r * 7,
                2 => r << 12,
                3 => 0xFFFF_FFFF_0000_0000 - r, // p − 1 − r: canonical, eight bytes
                _ => 0,
            }
        })
        .collect();
    let cells: Vec<FE> = words.iter().map(|&w| FE::from(w)).collect();
    let packed = pack_rows_narrow(&cells, width, rows).expect("packs");
    let mut padded: Vec<u64> = cells
        .iter()
        .map(|f| {
            use math::field::traits::IsPrimeField;
            crate::tables::types::GoldilocksField::canonical(f.value())
        })
        .collect();
    padded.resize(rows * width, 0);
    let expected =
        multilinear::narrow::NarrowColumns::pack_row_major(&padded, width).expect("packs");
    assert_eq!(packed.widths(), &[1, 2, 4, 8, 1]);
    assert_eq!(packed, expected);
    assert!(
        pack_rows_narrow(&cells[..7], width, rows).is_err(),
        "part of a row"
    );
    assert!(
        pack_rows_narrow(&cells, width, 8).is_err(),
        "more rows than the table"
    );
}

/// ★ The lean tail rule (`blake3_lean::chunk_rows_tail`) on the levels'
/// families of three blocks: level
/// 2's round rows (`7·N`) and head rows (`N`) for N = 7,199, 86,873 and
/// 163,322 compressions, at T = 0, 8, 10, 12, 14. At T = 0 (and any T at or
/// under the smallest chunk's log) it is today's cut exactly; at every T each
/// chunk is a power of two between the smallest and the cap, the chunks
/// cover the rows, the chunks before the tail are today's, the tail is one
/// chunk, it pads fewer than 2^T rows past the rows, and a larger T never
/// gives more tables. Prints a `B3L TAIL` line a case (tables, padded rows).
#[test]
fn the_lean_tail_rule_folds_each_familys_tail_into_one_padded_chunk() {
    use super::blake3_lean::{MAX_CHUNK_LOG, MIN_CHUNK_LOG, chunk_rows, chunk_rows_tail};
    for n in [7_199usize, 86_873, 163_322] {
        for (family, rows) in [("rounds", 7 * n), ("heads", n)] {
            let today = chunk_rows(rows, MAX_CHUNK_LOG, MIN_CHUNK_LOG);
            let mut last = usize::MAX;
            let mut line = Vec::new();
            for t in [0u32, 1, 3, 8, 10, 12, 14] {
                let chunks = chunk_rows_tail(rows, MAX_CHUNK_LOG, MIN_CHUNK_LOG, t);
                let padded: usize = chunks.iter().sum();
                assert!(
                    padded >= rows,
                    "{family} N={n} T={t}: the chunks cover the rows"
                );
                for &c in &chunks {
                    assert!(
                        c.is_power_of_two()
                            && (1 << MIN_CHUNK_LOG..=1 << MAX_CHUNK_LOG).contains(&c),
                        "{family} N={n} T={t}: chunk {c}"
                    );
                }
                if t <= MIN_CHUNK_LOG {
                    assert_eq!(chunks, today, "{family} N={n} T={t}: today's cut");
                } else {
                    // Today's chunks up to the tail, then one chunk.
                    let body = chunks.len() - 1;
                    assert_eq!(chunks[..body], today[..body], "{family} N={n} T={t}");
                    let left = rows - chunks[..body].iter().sum::<usize>();
                    assert!(left < 1 << t || chunks.len() == today.len());
                    assert!(
                        padded - rows < (1usize << t).max(1 << MIN_CHUNK_LOG),
                        "{family} N={n} T={t}: {} padding rows",
                        padded - rows
                    );
                }
                assert!(chunks.len() <= last, "{family} N={n}: T={t} adds tables");
                last = chunks.len();
                if matches!(t, 0 | 8 | 10 | 12 | 14) {
                    line.push(format!(
                        "T={t}: {} tables, {} padding rows",
                        chunks.len(),
                        padded - rows
                    ));
                }
            }
            println!(
                "B3L TAIL N={n} {family} ({rows} rows): {}",
                line.join(" · ")
            );
        }
    }
}

/// ★ The lean shape is cut under the format's tail rule (`TAIL_LOG`, 12):
/// its rounds and heads are `chunk_rows_tail`'s at that log for the counts of
/// three blocks, every chunk at or under its family's cap, and its tables
/// follow; the constant is pinned here (a moved value moves every lean
/// program's tables and identity).
#[test]
fn the_lean_shape_is_cut_under_the_formats_tail_rule() {
    use super::b3l_tables::{CHUNK_LOG, MIN_CHUNK_LOG, TAIL_LOG};
    use super::blake3_lean::chunk_rows_tail;
    assert_eq!(TAIL_LOG, 12);
    for n in [1usize, 7_199, 86_873, 163_322, 887_917] {
        let shape = B3lShape::of(n);
        assert_eq!(
            shape.rounds,
            chunk_rows_tail(7 * n, CHUNK_LOG, MIN_CHUNK_LOG, TAIL_LOG),
            "N={n}"
        );
        assert_eq!(
            shape.heads,
            chunk_rows_tail(n, CHUNK_LOG, MIN_CHUNK_LOG, TAIL_LOG),
            "N={n}"
        );
        assert!(
            shape
                .rounds
                .iter()
                .chain(&shape.heads)
                .all(|&c| c <= 1 << CHUNK_LOG)
        );
        assert_eq!(shape.table_num_vars().len(), shape.num_tables());
    }
}

/// ⛔ The tail at its bounds: the largest folded tail is 2^`TAIL_LOG` rows
/// (rows left one past 2^(`TAIL_LOG`−1) fold to it, padding all but one past
/// half), rows left at exactly 2^`TAIL_LOG` are one greedy chunk with no
/// padding, and one more row is that chunk and a smallest chunk. A tail that
/// would outgrow its family's cap is never made: the rule folds only a
/// remainder whose next power of two is at or under the cap and cuts greedy
/// pieces otherwise, so with a cap under the tail's log every chunk stays at
/// or under the cap and there are never more tables than the greedy cut's.
#[test]
fn the_lean_tail_at_its_bounds_is_one_chunk_or_the_greedy_cut() {
    use super::b3l_tables::{CHUNK_LOG, MIN_CHUNK_LOG, TAIL_LOG};
    use super::blake3_lean::{chunk_rows, chunk_rows_tail};
    let top = 1usize << TAIL_LOG;
    let cut = |rows| chunk_rows_tail(rows, CHUNK_LOG, MIN_CHUNK_LOG, TAIL_LOG);
    assert_eq!(cut(top / 2 + 1), vec![top], "the largest folded tail");
    assert_eq!(cut(top - 1), vec![top]);
    assert_eq!(
        cut(top),
        vec![top],
        "exactly 2^T: one greedy chunk, no padding"
    );
    assert_eq!(cut(top + 1), vec![top, 1 << MIN_CHUNK_LOG]);
    assert_eq!(
        cut(top / 2),
        vec![top / 2],
        "a power of two under 2^T: itself"
    );
    // A whole family under 2^T is one chunk.
    assert_eq!(cut(3), vec![1 << MIN_CHUNK_LOG]);
    assert_eq!(cut(0), Vec::<usize>::new());
    // The cap under the tail's log: greedy pieces at the cap until the rest's
    // next power of two fits it, never a chunk past the cap.
    assert_eq!(
        chunk_rows_tail(4095, 10, MIN_CHUNK_LOG, TAIL_LOG),
        vec![1 << 10; 4]
    );
    for rows in [3000usize, 4095, 5000, 70_000] {
        for cap in [8u32, 10, 11] {
            let chunks = chunk_rows_tail(rows, cap, MIN_CHUNK_LOG, TAIL_LOG);
            assert!(
                chunks.iter().all(|&c| c <= 1 << cap),
                "{rows} rows, cap 2^{cap}"
            );
            assert!(chunks.iter().sum::<usize>() >= rows);
            assert_eq!(
                chunks.len(),
                chunk_rows(rows, cap, MIN_CHUNK_LOG).len().min(chunks.len()),
                "{rows} rows, cap 2^{cap}"
            );
        }
    }
}

/// A program whose lean families' tails are padded under the tail rule:
/// 293 compressions (2,051 round rows: one round chunk of 2^12, 2,045 of its
/// rows padding; 293 head rows: one head chunk of 2^9), 2,049 one-output
/// selects (one mux chunk of 2^12, 2,047 padding rows), and three cap tables
/// of 4,096, 2,048 and 4 nodes read once each (6,148 cap rows: a full chunk
/// of 2^12, then the 2,052 left in one of 2^12, 2,044 of its rows padding;
/// three reads in one chunk of 8).
fn padded_tails() -> LfmProgram {
    let mut b = LfmBuilder::new()
        .with_wrap_hash(super::edsl::WrapHash::Blake3)
        .with_b3_lean(true);
    let mut digests = Vec::new();
    for i in 0..293u64 {
        let words: [Cell; 4] = core::array::from_fn(|w| {
            let lanes: LfmWord =
                core::array::from_fn(|k| FE::from((i << 8) | ((w as u64) << 4) | k as u64));
            b.digest_const(lanes).as_cell()
        });
        digests.push(b.b3_compress(B3Cv::Iv, B3Block::Lanes(words), 64, 11));
    }
    let x = b.felt_const(FE::from(0b1010_0101u64));
    let bits = b.bit_dec(x, 8);
    let (l, r) = (
        b.felt_const(FE::from(3u64)).as_cell(),
        b.felt_const(FE::from(9u64)).as_cell(),
    );
    let mut acc = b.felt_const(FE::zero());
    for i in 0..2049usize {
        let (chosen, _) = b.select(bits[i % 8], l, r);
        acc = b.add(acc, super::builder::Felt(chosen.0));
    }
    b.public(acc.as_cell());
    for d in digests.iter().rev().take(2) {
        b.public(d[0]);
    }
    for (tree, (nodes, index)) in [(4096u64, 4_000u64), (2048, 1_000), (4, 3)]
        .into_iter()
        .enumerate()
    {
        let cells: Vec<Cell> = (0..nodes)
            .map(|v| {
                b.digest_const([FE::from(((tree as u64) << 20) | v); 4])
                    .as_cell()
            })
            .collect();
        let handle = b.cap_table(&cells);
        let x = b.felt_const(FE::from(index));
        let bits = b.bit_dec(x, nodes.trailing_zeros() as usize);
        let out = b.cap_read(handle, &bits);
        b.public(out);
    }
    compile(b.finish())
}

/// ⛔ Which columns hold a lean table's counts, read off its interactions:
/// with the table's fixed prefix zero (a padding row), every count of every
/// interaction of every chunked lean table (rounds, heads, muxes, caps, cap
/// reads) is zero whatever the free cells hold, and reads only fixed
/// columns, but for two named exceptions: the cap's offer (`M`, a witness
/// held to 0 on a padding row by `M · (1 − IS_REAL) = 0`) and the byte
/// table's four counts (witnesses of a full 2^16-row table, never chunked or
/// padded). A count moved onto a free cell fails here, where a sample of
/// cells could miss it.
#[test]
fn every_lean_count_is_a_fixed_column_but_two_named_witnesses() {
    use super::blake3_lean::{head_interactions, round_interactions, table, table_interactions};
    use super::chips::{cap, cap_read, mux};
    use stark::lookup::{LinearTerm, Multiplicity};
    fn read(m: &Multiplicity) -> Vec<usize> {
        match m {
            Multiplicity::One => Vec::new(),
            Multiplicity::Column(c) | Multiplicity::Negated(c) => vec![*c],
            Multiplicity::Sum(a, b) | Multiplicity::Diff(a, b) => vec![*a, *b],
            Multiplicity::Sum3(a, b, c) => vec![*a, *b, *c],
            Multiplicity::Linear(terms) => terms
                .iter()
                .filter_map(|t| match t {
                    LinearTerm::Column { column, .. }
                    | LinearTerm::ColumnUnsigned { column, .. } => Some(*column),
                    LinearTerm::Constant(_) => None,
                })
                .collect(),
        }
    }
    let tables = [
        ("round", round_interactions(), round::PREP_WIDTH, true),
        ("head", head_interactions(), head::PREP_WIDTH, true),
        ("byte table", table_interactions(), table::PREP_WIDTH, false),
        ("mux", mux::bus_interactions(), mux::cols::PREP_WIDTH, true),
        ("cap", cap::bus_interactions(), cap::cols::PREP_WIDTH, true),
        (
            "cap read",
            cap_read::bus_interactions(),
            cap_read::cols::PREP_WIDTH,
            true,
        ),
    ];
    let mut witnesses = Vec::new();
    let mut counts = 0usize;
    for (name, interactions, prep, chunked) in tables {
        assert!(!interactions.is_empty(), "{name}: interactions");
        for (k, i) in interactions.iter().enumerate() {
            counts += 1;
            let columns = read(&i.multiplicity);
            assert!(
                !columns.is_empty(),
                "{name} interaction {k}: a count of no column"
            );
            let free: Vec<usize> = columns.iter().copied().filter(|&c| c >= prep).collect();
            if !free.is_empty() {
                witnesses.push((name, free));
                continue;
            }
            if chunked {
                // On a padding row: the prefix zero, every other cell its own
                // nonzero value (two fillings, so no two cells cancel).
                for salt in [1u64, 977] {
                    let v = i.multiplicity.evaluate_with(|c| {
                        if c < prep {
                            FE::zero()
                        } else {
                            FE::from(salt + 31 * c as u64)
                        }
                    });
                    assert_eq!(
                        v,
                        FE::zero(),
                        "{name} interaction {k}: a padding row's count"
                    );
                }
            }
        }
    }
    assert_eq!(
        witnesses,
        [
            ("byte table", vec![table::M_XOR]),
            ("byte table", vec![table::M_SPLIT]),
            ("byte table", vec![table::M_PAIR]),
            ("byte table", vec![table::M_R16]),
            ("cap", vec![cap::cols::M]),
        ],
        "the counts on cells the prover writes"
    );
    println!(
        "LEAN COUNTS: {counts} interactions, {} on witnesses",
        witnesses.len()
    );
}
