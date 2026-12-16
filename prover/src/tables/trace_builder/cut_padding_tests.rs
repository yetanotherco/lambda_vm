//! The padding of the tables a block cuts at a fixed number of rows
//! ([`CutPadding`]): the default and its knob, the count against a model of
//! the block's split, and KECCAK_RND's tables under each rule. Cut at the
//! last real row, a family's tables are the whole run's without the ones of
//! padding rows alone, and a table left out has every bus multiplicity at
//! zero.

use stark::lookup::{BusInteraction, Multiplicity};

use crate::tables::types::FE;

use super::*;

type Table = TraceTable<GoldilocksField, GoldilocksExtension>;

/// A table as (columns, rows, words row-major), held packed or wide.
pub(super) fn shape_and_words(t: &Table) -> (usize, usize, Vec<u64>) {
    match t.narrow_main() {
        Some(packed) => {
            let columns: Vec<Vec<u64>> = (0..packed.cols()).map(|c| packed.column(c)).collect();
            let words = (0..packed.rows())
                .flat_map(|r| columns.iter().map(move |column| column[r]))
                .collect();
            (packed.cols(), packed.rows(), words)
        }
        None => {
            let main = &t.main_table;
            let words = (0..main.height)
                .flat_map(|r| (0..main.width).map(move |c| *main.get(r, c).value()))
                .collect();
            (main.width, main.height, words)
        }
    }
}

/// `Ok` when every interaction of `interactions` has multiplicity zero on
/// every row of `table`: the table adds nothing to any bus but its padding
/// rows' byte checks. A multiplicity is read as the four call families' one
/// column, KECCAK's sum of its two mode bits, COPY's difference of two columns,
/// or COPY's linear form of columns and constants; another kind is an error,
/// never read as zero.
///
/// The one exception: a byte check of multiplicity 1 whose values vanish on a
/// row of zeros (KECCAK_RND's θ/ρ bytes, main's multiplicity fix) is sent by
/// every row, padding included, as `ARE_BYTES[0, 0]`. Its only counterparty is
/// BITWISE, which counts it per table the build makes
/// (`keccak_rnd_padding_rows`), so a table left out takes its sends with it.
pub(super) fn carries_nothing(
    table: &Table,
    interactions: &[BusInteraction],
) -> Result<(), String> {
    use stark::lookup::{BusValue, LinearTerm};
    let (cols, rows, words) = shape_and_words(table);
    let fe = |row: usize, column: usize| FE::from(words[row * cols + column]);
    for (i, interaction) in interactions.iter().enumerate() {
        let zero_on_padding = interaction.values.iter().all(|value| match value {
            BusValue::Packed { .. } => true,
            BusValue::Linear(terms) => terms
                .iter()
                .all(|term| !matches!(term, LinearTerm::Constant(c) if *c != 0)),
        });
        if interaction.bus_id == u64::from(crate::tables::types::BusId::AreBytes)
            && interaction.is_sender
            && matches!(interaction.multiplicity, Multiplicity::One)
            && zero_on_padding
        {
            continue;
        }
        let read: Vec<usize> = match &interaction.multiplicity {
            Multiplicity::Column(c) => vec![*c],
            Multiplicity::Sum(a, b) | Multiplicity::Diff(a, b) => vec![*a, *b],
            Multiplicity::Linear(terms) => terms
                .iter()
                .filter_map(|t| match t {
                    LinearTerm::Column { column, .. }
                    | LinearTerm::ColumnUnsigned { column, .. } => Some(*column),
                    LinearTerm::Constant(_) => None,
                })
                .collect(),
            _ => {
                return Err(format!(
                    "interaction {i}: its multiplicity is not a column, a sum, a difference or a \
                     linear form"
                ));
            }
        };
        if let Some(&column) = read.iter().find(|&&c| c >= cols) {
            return Err(format!(
                "interaction {i}: multiplicity column {column} of {cols}"
            ));
        }
        let at = |row: usize| -> FE {
            match &interaction.multiplicity {
                Multiplicity::Column(c) => fe(row, *c),
                Multiplicity::Sum(a, b) => fe(row, *a) + fe(row, *b),
                Multiplicity::Diff(a, b) => fe(row, *a) - fe(row, *b),
                Multiplicity::Linear(terms) => terms.iter().fold(FE::zero(), |acc, t| {
                    acc + match t {
                        LinearTerm::Column {
                            coefficient,
                            column,
                        } => {
                            let c = FE::from(coefficient.unsigned_abs());
                            let c = if *coefficient < 0 { -c } else { c };
                            c * fe(row, *column)
                        }
                        LinearTerm::ColumnUnsigned {
                            coefficient,
                            column,
                        } => FE::from(*coefficient) * fe(row, *column),
                        LinearTerm::Constant(k) => {
                            let k_fe = FE::from(k.unsigned_abs());
                            if *k < 0 { -k_fe } else { k_fe }
                        }
                    }
                }),
                _ => unreachable!("refused above"),
            }
        };
        if let Some(row) = (0..rows).find(|&row| at(row) != FE::zero()) {
            return Err(format!(
                "interaction {i}: its multiplicity is not zero at row {row}"
            ));
        }
    }
    Ok(())
}

/// `Ok` when `kept` is `today` (a family's tables with the whole run padded)
/// without its tables of padding rows alone: `kept` is `today`'s first
/// tables word for word, every table left out carries nothing on the bus, and
/// the last table kept holds a real row.
pub(super) fn is_today_without_its_padding_tables(
    kept: &[Table],
    today: &[Table],
    interactions: &[BusInteraction],
) -> Result<(), String> {
    if kept.len() > today.len() {
        return Err(format!(
            "{} tables kept of today's {}",
            kept.len(),
            today.len()
        ));
    }
    for (k, (got, want)) in kept.iter().zip(today).enumerate() {
        if got.narrow_main().is_some() != want.narrow_main().is_some() {
            return Err(format!("table {k} is not held as today's"));
        }
        if shape_and_words(got) != shape_and_words(want) {
            return Err(format!("table {k} is not today's"));
        }
    }
    for (k, table) in today.iter().enumerate().skip(kept.len()) {
        carries_nothing(table, interactions).map_err(|e| format!("table {k}, left out: {e}"))?;
    }
    match kept.last() {
        None if today.is_empty() => Ok(()),
        None => Err("every table left out".to_string()),
        Some(last) if carries_nothing(last, interactions).is_ok() => Err(format!(
            "table {}, the last kept, is padding alone",
            kept.len() - 1
        )),
        Some(_) => Ok(()),
    }
}

/// `count` permutations with distinct states, each 24 KECCAK_RND rows.
fn round_ops(count: usize) -> Vec<KeccakRoundOperation> {
    (0..count as u64)
        .map(|i| KeccakRoundOperation {
            timestamp: 4 * i + 1,
            input: std::array::from_fn(|l| {
                (i + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((l as u64) << 7)
            }),
            output: std::array::from_fn(|l| (i + 3).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ l as u64),
        })
        .collect()
}

/// KECCAK_RND's tables of `rows` rows under `padding`.
fn round_tables(
    ops: &[KeccakRoundOperation],
    rows: usize,
    padding: CutPadding,
    pack: bool,
    form: TraceForm,
) -> Vec<Table> {
    keccak_rnd_chunks_in_waves(ops, rows, 0, padding, pack, form, usize::MAX).expect("the chunks")
}

/// The default stops at the last real row: the type's default and a build's
/// default settings.
#[test]
fn the_default_is_the_last_real_row() {
    assert_eq!(CutPadding::default(), CutPadding::LastTable);
    assert_eq!(StreamSkip::default().cut_padding, CutPadding::LastTable);
}

/// The generic-key PoC's padding (`LAMBDA_VM_GK_PAD`) is off unless asked: with the word unset
/// every family's count is today's, at every size and cut.
#[test]
fn the_generic_key_padding_is_off_by_default() {
    if std::env::var_os("LAMBDA_VM_GK_PAD").is_some() {
        return;
    }
    for family in ["KECCAK_RND", "ECDAS", "KECCAK", "COPY", ""] {
        assert_eq!(gk_pad(family), 0, "{family}");
        for padding in [CutPadding::LastTable, CutPadding::WholeRun] {
            for (n, rows) in [
                (0, 16),
                (9, 0),
                (3, 16),
                (17, 16),
                (10_659 * 24, 1 << 16),
                (790_528, 1 << 17),
            ] {
                assert_eq!(
                    padding.tables_of(family, n, rows),
                    padding.tables(n, rows),
                    "{family} {n} {rows}"
                );
            }
        }
    }
}

/// The count against a model of the block's split: the whole table is
/// `n.next_power_of_two().max(4)` rows; no taller than the cut it is one
/// table; else it is cut into pieces of `rows` rows, and piece k holds a real
/// row when its first row is one (`k·rows < n`). The whole run padded counts
/// the pieces, the last-table rule the pieces with a real row.
#[test]
fn the_count_is_the_splits_pieces_and_those_with_a_real_row() {
    for log2 in 0..=8 {
        let rows = 1usize << log2;
        for n in 0..=600usize {
            let (pieces, real) = if n == 0 {
                (0, 0)
            } else {
                let total = n.next_power_of_two().max(4);
                if total <= rows {
                    (1, 1)
                } else {
                    let pieces = total / rows;
                    (pieces, (0..pieces).filter(|k| k * rows < n).count())
                }
            };
            assert_eq!(
                CutPadding::WholeRun.tables(n, rows),
                pieces,
                "n {n} rows {rows}"
            );
            assert_eq!(
                CutPadding::LastTable.tables(n, rows),
                real,
                "n {n} rows {rows}"
            );
            assert!(real <= pieces && (real > 0) == (n > 0), "n {n} rows {rows}");
        }
    }
    // A cut of no rows is no cut: one table, never a division.
    assert_eq!(CutPadding::WholeRun.tables(9, 0), 1);
    assert_eq!(CutPadding::LastTable.tables(9, 0), 1);
}

/// The counts at the sizes of three mainnet blocks (permutations × 24
/// KECCAK_RND rows at 2^16 rows a table, ECDAS steps at 2^17), with the whole
/// run padded and cut at the last real row.
#[test]
fn the_counts_at_three_blocks_sizes() {
    for (n, rows, whole_run, last_table) in [
        (10_659 * 24, 1usize << 16, 4, 4),
        (96_384 * 24, 1 << 16, 64, 36),
        (194_333 * 24, 1 << 16, 128, 72),
        (790_528, 1 << 17, 8, 7),
    ] {
        assert_eq!(CutPadding::WholeRun.tables(n, rows), whole_run, "{n}");
        assert_eq!(CutPadding::LastTable.tables(n, rows), last_table, "{n}");
    }
}

/// KECCAK_RND with the whole run padded is the block's split of the whole
/// table; cut at the last real row it is that split without its tables of
/// padding rows alone — every op count around the cut sizes, wide, packed
/// after the build and written packed. (The split is the block prover's, a
/// host build's.)
#[cfg(feature = "parallel")]
#[test]
fn keccak_rnd_cut_at_the_last_real_row_is_the_split_without_its_padding_tables() {
    let interactions = keccak_rnd::bus_interactions();
    let mut left_out = 0usize;
    for count in [1usize, 2, 3, 5, 6, 11, 21, 22, 43] {
        let ops = round_ops(count);
        for rows in [32usize, 64, 128] {
            let what = format!("{count} permutations at {rows} rows");
            let split =
                crate::block_whir::split_rows(keccak_rnd::generate_keccak_rnd_trace(&ops), rows);
            for (pack, form) in [
                (false, TraceForm::Wide),
                (true, TraceForm::Wide),
                (true, TraceForm::Narrow),
            ] {
                let today = round_tables(&ops, rows, CutPadding::WholeRun, pack, form);
                assert_eq!(today.len(), split.len(), "{what}: the split's count");
                for (k, (got, want)) in today.iter().zip(&split).enumerate() {
                    assert_eq!(
                        shape_and_words(got),
                        shape_and_words(want),
                        "{what}: table {k} with the whole run padded"
                    );
                }
                let last = round_tables(&ops, rows, CutPadding::LastTable, pack, form);
                assert_eq!(
                    last.len(),
                    CutPadding::LastTable.tables(count * 24, rows),
                    "{what}: the count"
                );
                is_today_without_its_padding_tables(&last, &today, &interactions)
                    .unwrap_or_else(|e| panic!("{what} (pack {pack}, {form:?}): {e}"));
                left_out += today.len() - last.len();
            }
        }
    }
    assert!(left_out > 0, "no table of padding rows alone was left out");
}

/// The check the tests above lean on refuses a cut one table short of the
/// real rows (the table it leaves out holds real rounds) and a cut one table
/// long (the last table it keeps is padding alone).
#[test]
fn a_cut_one_table_short_of_the_real_rows_is_caught() {
    let interactions = keccak_rnd::bus_interactions();
    // 11 permutations = 264 rows: 512 with the run padded, eight tables of 64
    // rows, the first five with a real row.
    let ops = round_ops(11);
    let today = round_tables(&ops, 64, CutPadding::WholeRun, false, TraceForm::Wide);
    let last = round_tables(&ops, 64, CutPadding::LastTable, false, TraceForm::Wide);
    assert_eq!((today.len(), last.len()), (8, 5));
    is_today_without_its_padding_tables(&last, &today, &interactions).expect("the rule's tables");

    let short = is_today_without_its_padding_tables(&today[..4], &today, &interactions)
        .expect_err("a table with real rows left out");
    assert!(
        short.starts_with("table 4, left out:") && short.contains("is not zero at row"),
        "{short}"
    );
    let long = is_today_without_its_padding_tables(&today[..6], &today, &interactions)
        .expect_err("a table of padding rows kept");
    assert_eq!(long, "table 5, the last kept, is padding alone");
    // A multiplicity the check cannot read as a column, a sum, a difference or a
    // linear form is an error, not a zero.
    let mut unread = keccak_rnd::bus_interactions();
    unread[0].multiplicity = Multiplicity::One;
    assert!(
        carries_nothing(&today[7], &unread)
            .expect_err("a constant multiplicity")
            .contains("is not a column, a sum, a difference or a linear form")
    );
    // A linear form with a constant term is read, not assumed zero: `1 - 0` on a
    // padding row is a send.
    let mut constant = keccak_rnd::bus_interactions();
    constant[0].multiplicity = Multiplicity::Linear(vec![stark::lookup::LinearTerm::Constant(1)]);
    assert!(
        carries_nothing(&today[7], &constant)
            .expect_err("a constant term")
            .contains("is not zero at row 0")
    );
    carries_nothing(&today[7], &interactions).expect("a table of padding rows alone");
}
